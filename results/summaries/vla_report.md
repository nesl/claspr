# VLA track: SimLingo as an end-to-end agent in CLASPR

Status: code, CPU tests, smoke debugging and the matrix driver are done; the 3-rep matrix was started at 22:30 (see Results). Details and decisions: `docs/simlingo_integration.md` section 17.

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

## Smoke findings (SB edge, rep 1) and the changes they caused
First GPU run (lane-following route, plans used as computed, lights not touched): `end_reason stopped`, no collision, plan age p50 92-111 ms, but the
ego weaved (steer +-1, yaw +-30 deg) from the moment SimLingo took over at the forced speed, left the lane and stopped at y of about 27, 123-137 m (bumper gap)
BEFORE the obstacle. So "stopped" was a real standstill of the ego, but not a response to the obstacle, and `brake_received_distance_m` (150 / 200 m) was the first
sustained brake right after the speed force (at 60 mph SimLingo brakes at once because the forced 26.8 m/s is 10 % above the speed it wants, about 16 m/s).
Causes found and what was done (all in `runners/simlingo`, logged `[vla]`):
1. Red lights: Town05 lights near the start were visible in the frames; SimLingo obeys them. Every traffic light is now frozen green in both clients (SB's other agents never see lights).
2. The lane-following route turns at the T-junction at y of about 0, while the Ch3 ego drives straight along its spawn heading (steering 0) to the car. SB route is now the
   scenario's own straight line from the spawn along the spawn heading (SC_stress keeps the leader's lane).
3. Stale plans: with plans 90-120 ms old at 15-18 m/s the lateral controller oscillates (steer +-1) even on the straight route (run `str_nocomp`). The plan is now re-expressed in the
   current ego frame with the ego odometry before `control_pid` (`vla_core.reproject`, default on, `--no-plan-compensate` for the raw stale plan). With it the ego drives straight (small
   transient at take-over only). Plan age is unchanged and still logged; the effect of plan staleness is therefore also measured by the comparison above (the raw-stale runs are kept in `results/VLA_dbg` and `results/VLA/_smoke1_lane_nocomp`, not in the matrix).
4. With the stable controller SimLingo still stops at the open junction at y of about 25 (120-145 m before the obstacle) in every variant. Offline check on the saved frames: the desired speed it predicts does not depend on the
   target-point distance (15 to 120 m) but on the image and the current speed, so this is SimLingo's own junction behaviour, not an artefact of the route input. The run ends at the first standstill.
   Consequence: in the SB scene the obstacle is never reached; `summary.json` carries `stop_far_from_obstacle` (stop bumper gap > 50 m), `brake_far_from_obstacle` (gap at the first brake > 50 m), `first_brake_distance_m` (alias of `brake_received_distance_m`), `first_brake_gap_m`.
   Read SB rows as "does not run into the car; stops at the junction first", not as obstacle-braking distances. This is recorded, not tuned away.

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
