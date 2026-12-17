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
* A6000 cells run at scheduler priority 5 (lead decision), Orin blocks take `/tmp/claspr_orin.lock` first; frames saved for rep 1 only; weights and envs on $CLASPR_SSD.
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

## Variants and controller choices (named)
* **Plan compensation (controller choice `ego-odometry reprojection`)**: before `control_pid` the newest plan is re-expressed in the CURRENT ego frame (`vla_core.reproject`), default on. It changes the delay semantics (the plan is
  no longer used as stale ego-frame geometry). **Plan age at actuation is measured BEFORE compensation** (actuation wall time minus capture wall time of the frame the plan came from). Ablation `rawstale` = same cells, edge, 1 rep, `--no-plan-compensate`.
* **SB** (Town05, as the other agents): the obstacle is reached only after two junctions; route = straight line along the spawn heading; lights frozen green.
* **SB_long** (Town04 straight highway, obstacle 400 m ahead, no junction on the path, `configs/scenarios/SB_long.yaml` unchanged): cells 36 mph (= 16 m/s, SimLingo's own cruise speed, so the speed force causes no overspeed brake), 40 and 60 mph.
* **SC_stress**: leader's lane as route (30/40 m targets), SC_stress profile unchanged; leader speed taken from the profile for TTC.
* **Flags, never dropped**: `takeover_artefact` (crash into anything but the obstacle within 8 s of the speed force, or yaw excursion above 25 deg in the first 3 s), `stop_far_from_obstacle`, `brake_far_from_obstacle` (gap above 50 m).

## Counts and timing
SB 24 cells (2 speeds x 4 placements x 3 reps) + 2 rawstale; SB_long 36 (3 speeds x 4 x 3) + 3 rawstale; SC_stress 12 (4 x 3) + 1 rawstale = 78 runs. Matrix wall time 82 min (22:52 to 00:14), a6000 blocks at prio 5, Orin blocks under the Orin lock
with the model loaded once per block (Orin load 32 s, warm-up 1.7 s). Frames saved for rep 1 (`results/VLA/frames`).

## Results (medians over 3 reps; full table in `vla_table.md`)
Server compute per frame: A6000 46-48 ms total (model ~35 ms + JPEG decode and preprocessing), Orin 180 ms (model 151 ms measured earlier, no compile). Plan age at actuation (p50): edge 100-120 ms, cloud wifi 130-150, cloud 5g 150-190, Orin 290-315 ms.

| cell (SB_long, straight road) | stop gap m | first-brake gap m | collided obstacle (of 3) | takeover artefact (of 3) | plan age p50 / p90 ms |
|---|---|---|---|---|---|
| edge 36 mph | 0.2 | 8.0 | 1 | 1 | 111 / 126 |
| edge 40 mph | -0.4 | 10.7 | 1 | 1 | 101 / 106 |
| edge 60 mph | 29.4 | 373 (overspeed brake) | 0 | 3 | 111 / 114 |
| cloud wifi 36 / 40 / 60 mph | 37.0 / 68.3 / 34.6 | 37.0 / 35.7 / 370 | 0 / 1 / 1 | 2 / 3 / 3 | 131-149 / 150-179 |
| cloud 5g 36 / 40 / 60 mph | 127 / - / -165 | 127 / - / 366 | 0 / 0 / 0 | 3 / 3 / 3 | 156-182 / 244-271 |
| Orin 36 / 40 / 60 mph | -326 / -358 / 82 | -326 / -340 / 365 | 0 / 0 / 0 | 3 / 3 / 3 | 287-315 / 372-379 |

Clean runs (no take-over artefact), edge 36/40 mph, 4 runs: SimLingo's first sustained brake comes 7 to 15 m before the obstacle (0.4 to 0.9 s at 16 to 18 m/s), it stops 0 to 2 m from it in 2 runs, hits it at 2.4 and 3.7 m/s in 2 runs
(one of these is the 36 mph rep 1, flagged because of a 28 deg hand-over yaw), and in one 36 mph run it passes the obstacle without a stop. Raw-stale edge cells (1 rep each) behave the same in the clean cells (40 mph: first brake 8.8 m, stop 2.3 m), crash at 36 mph (hit at 1.6 m/s), and at 60 mph show no hand-over yaw excursion (2.8 deg versus 84 / 47 / 50 deg with compensation on), i.e. the compensation did not help at the 60 mph hand-over here (n = 1 versus 3, no conclusion).

| cell (SB, Town05) | stop gap m | stops far (of 3) | brakes far (of 3) | takeover artefact (of 3) | plan age p50 |
|---|---|---|---|---|---|
| edge 40 / 60 mph | 144 / 145 | 3 / 3 | 3 / 3 | 1 / 3 | 121 / 116 |
| cloud wifi 40 / 60 | 144 / 146 | 3 / 3 | 3 / 3 | 3 / 3 | 137 / 143 |
| cloud 5g 40 / 60 | 141 / 132 | 3 / 3 | 3 / 3 | 3 / 3 | 190 / 185 |
| Orin 40 / 60 | -181 / -11 | 0 / 0 | 0 / 3 | 3 / 3 | 306 / 303 |

| SC_stress | n | gap RMS m | min bumper gap m | collisions (of 3) | min TTC s | ego speed mean m/s | plan age p50 ms |
|---|---|---|---|---|---|---|---|
| edge | 3 | 14.7 | 1.8 | 1 | 0.37 | 6.7 | 100 |
| cloud wifi | 3 | 41.1 | 10.5 | 0 | 4.26 | 2.4 | 149 |
| cloud 5g | 3 | 60.5 | 10.4 | 1 | 4.25 | 2.9 | 151 |
| Orin | 3 | 48.4 | 3.0 | 1 | 14.2 | 0.7 | 301 |
| edge raw-stale (1 rep) | 1 | 93.6 | 13.1 | 0 | 3.91 | 2.0 | 100 |

## Clean hand-over variant (SB_long, SimLingo drives from rest at its own speed, no speed force, no take-over transient)
9 runs, 00:16 to 00:34 PST, 0 failed. `--own-drive`: SimLingo actuates from the first plan (brake held until then), accelerates to about 17 m/s in about 5 s and drives about 25 s on the straight road before the obstacle. Brakes at the very start are ignored for the first-brake metric (counted once the ego exceeded 5 m/s).

| placement | n | stop gap m (per rep) | first-brake gap m (per rep) | collided obstacle | collided other | plan age p50 / p90 ms |
|---|---|---|---|---|---|---|
| edge | 3 | 0.4 / passed the obstacle / -0.4 | 9.9 / 5.9 / 6.8 | 1 (1.9 m/s), 1 passed without stopping | 0 | 115 / 124 |
| cloud wifi | 3 | 3.7 / -0.4 / (lane loss) | 3.7 / 22.0 / (lane loss) | 1 (2.4 m/s) | 1 (lane loss, never reached the obstacle) | 149 / 164 |
| Orin | 3 | never reached the obstacle in any rep | - | 0 | 1 (others ended as lane departure / spin) | 317 / 373 |

Reading (SimLingo behaviour, no hand-over artefact in these runs; `takeover_artefact` False everywhere):
* With ~100-150 ms plan age SimLingo drives the straight road stably at its own speed (steer within +-0.06) and reacts to the stationary broadside car late: first sustained brake 4 to 22 m before it (median 7 m at 16 to 17 m/s, i.e. about 0.4 s), which gives a stop 0 to 4 m from it in 2 of 6 edge/cloud runs, a low-speed hit (1.9 and 2.4 m/s) in 2 of 6, one pass without stopping and one lane loss. It does not brake for the obstacle at a useful distance.
* With the real Orin (server 180 ms, plan age p50 about 320 ms) it cannot hold the lane even from a standing start: steer saturates at +-1 at about 10 m/s in the acceleration phase and all three reps end in a lane departure or spin within seconds, without reaching the obstacle. This is a latency effect (compensation on), not a forced-speed transient.
* So the earlier SB_long 36/40 mph edge cells (flagged runs excluded) and this clean variant agree on the edge: braking 7-15 m before the car; the cloud wifi result sits at the same order with one lane loss; Orin fails earlier than any obstacle response can be seen.

### Day 3 additions (own-drive, A6000 only; no Orin runs)
| cell | n | per rep | plan age p50 / p90 ms |
|---|---|---|---|
| cloud 5g own-drive | 3 | rep1: no brake, stopped in unsafe zone; rep2: first brake 81 m before the car (a far, overspeed-type brake); rep3: first brake 68 m past the obstacle (never stopped in time) | 192 / 451 |
| edge own-drive, raw-stale plans (no compensation) | 2 of 3 so far | rep1: first brake 4.7 m before the car, TTC 0.8 s; rep2: no brake, unsafe stop | 104-336 / 149-545 |

Reading: on 5g the three reps disagree (192 ms p50, p90 450 ms, max about 1 s), so no single median is meaningful; the delay jitter, not only its mean, matters. Raw-stale on the edge is not better than compensated (edge compensated: first brake 5.9-9.9 m, all 3 reps reached the car), but with n=2 it is not a significant difference; third rep still queued behind higher-priority jobs. Orin compile test (`--compile vit+layers`): model 142 ms vs 146 ms, server 170 ms vs 177 ms, i.e. no server-side speed-up (Dynamo recompile limit in the Qwen cache loop); plan age ~320 ms on the Orin is mostly 170 ms server time plus link/capture delay. Orin own-drive repeat not run (Orin freeze ordered by the lead).

## What is SimLingo behaviour and what is a harness effect
SimLingo behaviour (holds for any harness that gives it a camera, speed and route):
* It stops at the open Town05 junction at y of about 25 even with green lights and a stable controller (SB edge: 3/3 at both speeds), 120-150 m before the obstacle; the SB rows therefore say nothing about obstacle braking.
* On the straight road it does not react to the broadside car until 7-15 m (edge, clean runs): it stops 0-2 m from it or hits it at low speed; it does not brake for the obstacle at 60 mph beyond its overspeed brake.
* It brakes at once when forced above its preferred speed (about 16 m/s): the 60 mph first-brake gaps of 365-375 m (SB_long) and 190-198 m (SB) are overspeed brakes, not obstacle brakes (`brake_far_from_obstacle`).
* In SC_stress it drives slowly (mean 2-7 m/s against the leader's 10 m/s) and keeps large gaps; the edge cell has the smallest gap error but the closest approach (1.8 m, TTC 0.37 s, 1 collision in 3).
* It is sensitive to plan age: with 290-315 ms (Orin) every SB/SB_long run ends in a lane departure or crash, with 150-190 ms (cloud 5g) most do, with about 100-120 ms (edge) the clean runs are possible.
Harness effects (do not read as obstacle-response results):
* The speed force: the ego is accelerated by `set_target_velocity` to 17.9 or 26.8 m/s and SimLingo takes over at a speed it did not choose. The resulting yaw excursions and crashes at hand-over are what `takeover_artefact` flags (all Orin cells, nearly all cloud cells, 60 mph edge cells). The 36 mph SB_long edge cell is the one with almost no forced step.
  The Orin crash at take-over (`collided_other`, rep 1) was checked: yaw excursion 95-180 deg within 3 s of the force, 300 ms plan age, in all 6 Orin SB reps: it is a hand-over transient at high plan age, flagged and kept. Whether it would also occur for a vehicle that is already driving SimLingo's own plan at that speed is not tested.
* Plan compensation (controller choice above) and the 30/40 m target distance (the model's predicted speed does not depend on it, checked offline).
* Frozen green lights, straight route instead of the lane (SB), CARLA async world at 20 Hz.
* Cloud rows include the emulated delay line (wifi / 5g traces), Orin rows the real 180 ms server; both are real placement effects and are mixed with the hand-over transient above.

## Not done / open
* No arbiter (SD) rung was added (profile row only, not in scope). Thor tier is a placeholder.
* Clean hand-over for 5g cloud was not run (edge, cloud wifi and Orin only, as requested).
* Rep counts are 3 per cell (1 for rawstale); no confidence intervals.
