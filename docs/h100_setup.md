# H100 cloud tier: setup and use

## QUICKSTART (run on flash; the H100 is driven over ssh)

```bash
ssh-copy-id USER@H100 && ssh USER@H100 nvidia-smi                          # 1. key login works, GPU visible
cd /home/pragya/claspr && git status --short | head                        # 2. the checkout that gets synced to the H100 (HEAD)
bash deploy/h100/run_all.sh --h100 USER@H100 --check                       # 3. read-only prerequisite check + cell counts
bash deploy/h100/run_all.sh --h100 USER@H100 --dry-run --reps 3 | less     # 4. print every command, run nothing
bash deploy/h100/run_all.sh --h100 USER@H100 --reps 3                      # 5. setup, verify, netprobe, profile, SB, SC, SD, summary
bash deploy/h100/run_all.sh --h100 USER@H100 --reps 3                      # 6. after an interruption: same command, resumes
bash deploy/h100/run_all.sh --h100 USER@H100 --only sb --reps 5            # 7. paper cells: 5 reps of one stage
bash deploy/h100/run_all.sh --h100 USER@H100 --from sc                     # 8. continue from a stage
bash deploy/h100/run_all.sh --h100 USER@H100 --only alpasim --with-alpasim # 9. optional AlpaSim go/no-go (installs nothing)
less results/summaries/h100_cloud_cells.md                                 # 10. H100 vs A6000 cloud_shared rows + h100_profiling
```

State and logs: `results/h100_run_all/` (`stages/<stage>.done`, `run_all.log`); per-run outputs in `results/h100_cells/`.
Stages are described in section 11.

Scope: the H100 host runs the CLASPR model servers (the "cloud" tier). CARLA, the client, the
analysis and all result post-processing stay on flash. Everything below lives in `deploy/h100/`.

## 1. What you must provide

| Item | Needed | Notes |
|---|---|---|
| ssh access | user, host, port, key | Key-based login. `ssh -A` (agent forwarding) is useful if the repo is private. |
| sudo | not required | Everything installs under `$HOME`. If the NVIDIA driver is missing, that needs root (provider image should have it). |
| NVIDIA driver | >= 525 (cu121 wheels); 550+ recommended for the vLLM env (torch 2.6) | H100 needs CUDA >= 11.8, so cu121 wheels are fine. `nvidia-smi` must work. |
| Docker | not required | Servers run natively in conda envs. |
| Disk | about 70 GB free in `$HOME` for the default install | envs 24 GB (core 9.6, det 6.0, vlm 8.1; +6.5 for SimLingo), models 25 GB (Qwen 7B 16 GB, 3B 7 GB, rest 2 GB), 20 GB margin. `--models` or `--skip-models` shrinks it. |
| Network (H100 side) | outbound https to github.com, huggingface.co, repo.anaconda.com, pypi.org, download.pytorch.org | `--check` tests these. If GitHub is blocked, use the tarball path (section 2). |
| Inbound | TCP 12000-12099 from flash, or only ssh | If only ssh is open use the tunnel (section 5). |
| Python | system `python3` >= 3.6 (only for the manifest reader); Miniconda is installed by the script | |

## 2. The one command

On the H100:

```bash
git clone https://github.com/nesl/claspr && bash claspr/deploy/h100/setup.sh
```

If the repo is private: either `ssh -A user@h100` and clone `git@github.com:nesl/claspr.git`, or
`export GITHUB_TOKEN=...` (read access) before running; the script uses it only as an http header for
`git fetch`, never writes it to disk. If the H100 cannot reach GitHub at all, on flash:

```bash
bash deploy/h100/pack.sh ~/claspr_src.tgz && rsync -avP ~/claspr_src.tgz user@h100:
# on the H100:
tar xzf claspr_src.tgz && bash claspr/deploy/h100/setup.sh      # tarball has no .git: repo stage is a no-op
```

Dry run first (changes nothing, writes no log; verifies GPU, driver, disk, network, prints every command it would run):

```bash
bash claspr/deploy/h100/setup.sh --check
```

Options: `--only STAGE` (preflight conda repo envs models engines), `--skip-models`,
`--models yolo11m,yolo11x,...` (names from `deploy/h100/models.yaml`), `--with-simlingo` (optional SimLingo env
and 2.4 GB checkpoint, InternVL2-1B via `--models internvl2-1b`), `--no-engines`, `--gpu N`.
Environment overrides: `CLASPR_ROOT`, `CONDA_ROOT` (default `~/miniconda3`), `CLASPR_MODELS` (default `~/claspr_models`),
`HF_HOME` (default `~/claspr_hf`), `CLASPR_STATE` (default `~/.claspr_h100`). Log: `~/claspr_setup.log`.
Safe to re-run: envs are skipped when the requirements hash matches, models when size/sha256 (or the pinned HF
revision marker) match, downloads resume (`curl -C -`).

Stages: (a) preflight, (b) Miniconda if absent, (c) `git fetch` + fast-forward of `main`, (d) conda envs
`claspr-core` (py3.8, carla 0.9.15 client, torch 2.2.0+cu121, ultralytics 8.3.253, TensorRT 10.3 wheels),
`claspr-det` (py3.10, torch 2.5.1+cu121, transformers 4.49.0, timm, CLIP), `claspr-vlm` (py3.11, vllm 0.8.5, torch 2.6.0),
optional `claspr-simlingo` (py3.8.18), all pinned from `pip freeze` of the flash envs
(`requirements-*.txt`), (e) models with sha256/size checks and HF revisions pinned to the flash copies
(`hf_transfer` enabled), (f) TensorRT engines.

Expected duration on a data-center connection: envs 15-30 min (torch, vllm and nvidia wheels are about 8 GB per env),
models 5-15 min (25 GB with hf_transfer), engines about 5 min. Then verify:

```bash
bash claspr/deploy/h100/verify.sh        # yolo11m server + 20 synthetic frames; non-zero exit on failure
```

## 3. TensorRT engines

`deploy/h100/build_engines.sh --gpu 0 [--models yolo11l,yolo11m]` builds FP16 engines on the H100
(`$CLASPR_MODELS/engines/<model>_fp16_h100.engine` plus `.meta.json` with TensorRT, torch, CUDA, ultralytics, GPU).
Never copy engines between machines. The current servers load `.pt` weights; engines feed latency tables.

## 4. Servers

```bash
bash claspr/deploy/h100/servers.sh list
bash claspr/deploy/h100/servers.sh start yolo11m yolo11x --gpu 0     # waits until each server is ready
bash claspr/deploy/h100/servers.sh status
bash claspr/deploy/h100/servers.sh stop                              # all
```

| rung | env | port |
|---|---|---|
| yolo11m / yolo11x | claspr-core | 12000 / 12001 |
| yoloworld, gdino_tiny, gdino_base, detr | claspr-det | 12002 .. 12005 |
| qwen3b_grounding, qwen3b_decision, qwen7b_grounding, qwen7b_decision | claspr-vlm | 12006 .. 12009 |
| echo (no model, network probe) | claspr-core | 12090 |

Servers bind 0.0.0.0, run under nohup with pid files in `$CLASPR_STATE/servers/<rung>/`, load the model, warm up
(`--warmup 10`), then write a ready file; `start` blocks until ready (Qwen loads take minutes). GPU assignment is
`CUDA_VISIBLE_DEVICES` with PCI bus order (`--gpu N`, or `H100_GPU_<rung>=N`). The servers (runners/model_server.py,
runners/fm/server.py) accept ONE client connection and exit after the brake decision, so each rung runs under a small
supervisor that relaunches it (fresh `run_NNNN/` log dir, model reloaded and warmed). Wait for `READY` in
`status` between runs. Never open a TCP connection to a server port as a health check (it would consume the connection);
use `status`. Detector parameters (ROI, conf, trigger, extra delay) are read from `configs/scenarios/SB.yaml`.

## 5. Connecting from flash

Direct: the client flags are `--server-host <H100 address> --server-port <port>`. Tunnel (only ssh open, or no public ports):

```bash
ssh -N -L 12001:127.0.0.1:12001 user@h100 &       # then use --server-host 127.0.0.1 --server-port 12001
```

A tunnel adds its own latency and TCP-over-TCP effects; measure with `netprobe.sh` through the same path.

`runners/run_experiment.py` always spawns a local server. To run against the remote one, apply the small additive
patch once (adds `--remote-server` and `--remote-logs`; the lead owns that file):

```bash
git apply deploy/h100/remote_server.patch
```

First cloud-tier SB run (CARLA up on flash as usual, server `yolo11x` started on the H100):

```bash
python -m runners.run_experiment --scenario SB --tier cloud_h100 --network none --model yolo11x --rep 1 --seed 1000 \
  --server-host H100_ADDR --server-port 12001 --remote-server \
  --remote-logs user@H100_ADDR:.claspr_h100/servers/yolo11x --model-gpu 1
```

`--network none` uses the real network only. The H100 server logs (`server_frames.csv` etc.) are rsynced into the run
directory before post-processing. Note: `meta` records the flash GPU fields; the tier is `cloud_h100`. Also set
`host:` of `cloud_h100` in `configs/tiers.yaml` and `enabled: true` when you want it recorded.

## 6. Profiling (4c protocol)

On flash: `bash deploy/h100/pack_frames.sh` (about 135 MB: cloud none rep1 + device none rep1, screen2, 40 mph car, the
frames behind `profiling_rungs.md`), `rsync -avP ~/claspr_frames_rep1.tgz user@h100:`. On the H100, with no other GPU jobs
(stop `servers.sh`):

```bash
bash claspr/deploy/h100/profile.sh --gpu 0               # all 10 rungs; or --models yolo11m,gdino_tiny
```

Runs `analysis/profiling/run_profile.py` per model (batch 1, 10 warm-ups, 200-frame latency sample) and `analyze.py`,
writing `results/summaries/h100_profiling.md/.csv` (same columns as `profiling_rungs`) and PNGs. Exclusive-GPU evidence:
nvidia-smi compute apps + uptime before/after every model in `results/h100_profile_raw/exclusive_snapshots.txt`;
the script aborts when foreign compute processes are on the GPU (`--allow-shared` overrides, and the run is marked).
Note `run_profile.py`'s own `contaminated` flag only checks the A6000 bus id and is meaningless on the H100; rely on the snapshots.
Copy `h100_profiling.*` back to flash.

## 7. Network profile flash <-> H100

On the H100 `bash servers.sh start echo` (optionally `iperf3 -s`), then on flash:

```bash
bash deploy/h100/netprobe.sh --host H100_ADDR --n 300 --interval 0.5
```

ping (50x), iperf3 if present, then 300 x 20 KB and 300 x 1 MB frame round trips through the real framing. Output in
`results/network_probe/h100_<time>/`: `h100_rtt_20kb.txt` (one RTT ms per line, same format as
`configs/network/traces/*.txt`), `h100_rtt_1mb.txt`, `summary.json`, `PROVENANCE.md` (hosts, time, quantiles, md5).
To use it: copy `h100_rtt_20kb.txt` to `configs/network/traces/h100.txt` and add a profile `h100` to `configs/network.yaml`.
Repeat at other times of day and concatenate for a trace comparable to the 48 h WiFi trace.

## 8. Troubleshooting

- `nvidia-smi` fails: driver missing or container without GPU access; nothing else works until fixed.
- `pip install` of `carla==0.9.15` fails: check the python is 3.8 and the arch is x86_64; the client wheel is only needed by the CARLA client, the servers do not import it.
- `clip @ git+https://github.com/ultralytics/CLIP.git`: needs github.com reachable (used by YOLO-World).
- vLLM `CUDA error` / driver too old: driver < 550 with torch 2.6; update the driver or skip the vlm env/models.
- HF 429/slow: set `HF_TOKEN`, rerun; downloads resume. Disk full: `df -h`, rerun with `--models`.
- `start` hangs on a Qwen rung: look at `$CLASPR_STATE/servers/<rung>/run_NNNN/server.log` (OOM: vLLM `gpu_memory_utilization` 0.30/0.55 of the GPU in `runners/fm/backends.py`; do not co-locate with other jobs).
- Port in use after a crash: `servers.sh stop`, then `ss -ltnp | grep 120`.
- Client cannot connect: firewall/security group, or use the ssh tunnel.

## 9. Not covered

CARLA and the client remain on flash (the H100 never renders). The SimLingo benchmark loop itself, the Orin tier and
Class A/B/C experiment drivers are untouched. Engines are not shipped. Flash GPUs and envs are never used or modified by these scripts.

## 10. Tests

`python -m pytest -q tests/test_h100_deploy.py` (manifest parse, requirement pins vs the flash envs, sha256 vs flash copies,
rung table, `setup.sh --check` read-only, probe through the echo server). No `shellcheck` was available on flash; scripts pass `bash -n`.

## 11. run_all.sh: the whole night in one command

`deploy/h100/run_all.sh --h100 USER@HOST [--addr ADDRESS] [--reps 3|5] [--gpu N] [--models LIST] [--retry-failed]` runs on flash and
chains: `setup` (git archive of the flash HEAD to `~/claspr` on the H100, then `setup.sh`, so client and servers run identical code),
`verify`, `netprobe` (real flash<->H100 RTT/bandwidth, `results/network_probe/h100_runall/`), `profile` (frames out, `h100_profiling.*` back),
`sb`, `sc`, `sd` (cells below), `summary`, and optional `alpasim`. `--dry-run` prints everything and runs nothing; `--check` is read-only;
`--from STAGE`, `--only STAGE`, `--force` (ignore done markers). Inside `sb/sc/sd` a run whose output exists is skipped, a run that fails
twice writes `failed_<id>.json` (skipped until `--retry-failed`). No A6000 lock is used (the A6000 is not used); CARLA runs in one container
on the 3090 Ti (port 2700) and is removed when the driver ends.

Cells (`deploy/h100/cells.py plan --suite all --reps 3` lists them; 173 at 3 reps):

| suite | cells | notes |
|---|---|---|
| SB (153) | yolo11x, yoloworld, gdino_tiny, qwen7b_decision x {car 40, car 60, person 20, person 30 mph} x {none, wifi, 5g} x reps, plus yolo11x car 40 with trigger `dnn_era` (tier `cloud_h100_dnn_era`) | `runners.run_experiment --remote-server`, trigger default `time_window_rate`, JPEG framing, tier `cloud_h100`, label `h100`; the model server on the H100 is switched per model |
| SC (18) | Class C cloud perception `cd` (cloud perception, device control) and `cc` x {none, wifi, 5g} x reps | YOLOv8x + SORT, PID with the default controller (coast fallback + gap integral); the device server stays on flash, the cloud role (`runners.sc.servers --role cloud`, `--bind 0.0.0.0`) is started per run on the H100 via ssh on port 12050; `cloud_host` in the run config points the flash device server at it |
| SD (2 batches) | reveal gap 50 m x {wifi, 5g} x {arbiter, always_edge} x reps, edge placement = H100 (`run_batch --edge-host`, `--no-device`) | `always_edge` with the H100 as edge is the "always_cloud" row (`always_cloud(h100)` in the summary); SD servers (`sd_yolo11m/11x/yoloworld`, ports 10711-10713) run under `servers.sh`; the Orin is not used |

The wifi/5g delay line (`configs/network/traces`) is applied on top of the real flash<->H100 link; `none` is the raw link. Use the
netprobe trace (section 7) to add an `h100` profile if you want the measured link itself as a named condition.

Summary: `results/summaries/h100_cloud_cells.md/.csv` has `source` = `h100` or `a6000` rows (SB from `fm_summary` columns, SC from
`sc2_postprocess` groups vs `class_c_v2_groups.csv` cloud/cloud and cloud/device PID rows, SD per policy/net vs the latest A6000 sweep
`summary.csv`) and the `h100_profiling` vs `profiling_rungs` p50 table.

Minimal edits outside deploy/ (all additive): `runners/sc/servers.py` (`--bind`, `--cloud-host`), `runners/sc/run_sc.py` (`cloud_host`
config key: do not spawn the cloud server locally), `runners/sd/run_batch.py` (`--edge-host`).

## 11b. Network access: open 12000-12099 on the H100 OR use the tunnels (default)

By default `run_all.sh` opens `ssh -L` tunnels itself (one ControlMaster connection, closed when the script ends) for the ports 12000-12009
(SB servers), 12050 (SC cloud), 12090 (echo/netprobe) and 10711-10713 (SD servers), and the client connects to `127.0.0.1`. Nothing has
to be opened on the H100 firewall beyond ssh. Ports already in use locally are skipped with a warning; the SD stage needs 10711-10713 free
on flash (stop other jobs' SD edge servers first). With `--no-tunnel` the client uses `--addr` directly and TCP 12000-12099 plus 10711-10713
must be reachable. Tunnelled latency includes the ssh hop, so for the netprobe the ping goes to the real host and the frame probes go
through the tunnel; for a pure link measurement run `netprobe.sh --host H100_ADDR` by hand with the ports open.

## 12. AlpaSim preflight (optional)

`bash deploy/h100/run_all.sh --h100 USER@H100 --only alpasim --with-alpasim` runs `deploy/h100/alpasim_preflight.sh` on the H100:
driver >= R580, docker compose + NVIDIA Container Toolkit, GPU memory >= 48 GB, free disk (>= 150 GB is a planning figure, upstream states
none), uv/Rust/HF token as warnings; prints `ALPASIM: GO` or `NO-GO` with the blockers and never installs anything. Requirements come
from `results/summaries/t6_feasibility_notes.md`.
