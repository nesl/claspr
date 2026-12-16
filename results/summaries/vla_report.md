# VLA track: SimLingo as an end-to-end agent in CLASPR

Status at hand-over (night of 12-15 to 12-16): code, CPU tests and the resumable matrix are done; no timed run has been made
(night rules: A6000 queue priorities 1 to 3 first). Details and decisions: `docs/simlingo_integration.md` section 17.

## What exists
| piece | file |
|---|---|
| model server (framing protocol, JPEG frames, action-only fast build, `--text` ablation, `--persistent`, per-frame `server_frames.csv`) | `runners/simlingo/server.py` |
| client: persistent sender/listener (no thread per plan), delay line, plan age; SB (subclass of `SBClient`) and SC_stress clients | `runners/simlingo/client_vla.py` |
| controller (port of `control_pid`), route targets from the CARLA lane, prompt, camera matrices, SC metrics | `runners/simlingo/vla_core.py` |
| one run (server spawn or reuse, client, run_meta, postprocess) | `runners/simlingo/run_vla.py` |
| Orin server start/stop (torch 2.11 venv, merged LoRA + sdpa, no compile) | `runners/simlingo/orin_server.sh` |
| smoke client for any running server | `runners/simlingo/smoke_client.py` |
| resumable rep-major matrix driver | `analysis/run_vla_matrix.py` |
| tiers `device_orin_simlingo`, placeholder `device_thor_simlingo` | `configs/tiers.yaml` |
| tests | `tests/test_vla.py` (controller, targets, prompt, metrics, link with a fake server and thread count), `tests/test_vla_prep_cpu.py` (tokenisation and tensors against `results/sl/dump/step*.pt`) |

## Decisions
* Route and command: 1 m lane-following points from the CARLA map, target points 30 m and 40 m ahead in the ego frame, command "follow the road". The model has no
  target-speed input: it chooses the speed from the image, so 40/60 mph (SB) and the leader profile (SC_stress) are scenario conditions, not commands.
* Camera: SimLingo's own 1024x512, fov 110, at (-1.5, 0, 2.0), 20 Hz, for both scenarios (not the SB camera). Same preprocessing as the agent (verified on CPU).
* SB: Ch3 launch and speed force at y < 90, then only SimLingo actuates. "First brake" = first contiguous brake of at least 0.3 s; postprocess unchanged.
* SimLingo brakes by itself: no trigger, no rate-aware logic. Plan age at actuation is logged per control tick (`plan_age_ms`) and summarised (p50/p90/p99/max).
* A6000 cells run at scheduler priority 5 (lead decision), Orin blocks take `/tmp/claspr_orin.lock` first; frames saved for rep 1 only; weights and envs on /mnt/ssd.
* SD arbiter rung: profile row only (A6000 34.7 ms, Orin 151 ms); not added here.

## Matrix (3 reps): `python -m analysis.run_vla_matrix` (resumable; `--list` shows what is left)
| scenario | cells per rep | placements |
|---|---|---|
| SB | 2 speeds x 4 = 8 | edge, cloud wifi, cloud 5g, real Orin |
| SC_stress | 4 | edge, cloud wifi, cloud 5g, real Orin |

36 runs, 12 blocks (one persistent server and one CARLA per block; a6000 blocks at `--prio 5`, Orin blocks flock orin then the scheduler, 60 s yield between blocks).
Order: rep-major, SB before SC_stress inside a rep. ETA from component timings (not yet measured end to end): A6000 SB block about 7 min (server build and compile
warm-up about 2 min, CARLA 45 s, 6 runs of about 30 s), Orin SB block about 6 min (Orin load plus 2 runs), A6000 SC block about 7 min (3 runs of about 80 s),
Orin SC block about 5 min: about 25 min per rep, about 1.3 h for 3 reps plus retries. Command:
`cd /home/pragya/claspr-wt/sl && python -m analysis.run_vla_matrix --reps 3 --stop-at "2026-12-16 06:30"` (use the claspr-simlingo or core python that has carla and yaml).
The scheduler's DRIVERS table needs an entry for prio 5 matching `analysis.run_vla_matrix` (a6000_sched.py is not edited here).

## Not done / open
* No end-to-end CARLA run yet (queue rule). First thing tomorrow: one SB edge cell (`--only SB --placements edge --reps 1`) and check `summary.json`
  (`braked_by_itself`, `plan_age_ms_p50`, collision) before the full matrix; SimLingo may well not stop for the static car (that would be a finding).
* The Orin needs `/run/user/1000/claspr_sl` populated (`runners/orin/fetch_models.sh`; tmpfs, volatile) and a first rsync of `runners/simlingo`.
* Target-point distance (30/40 m) is a choice; sensitivity is untested.
