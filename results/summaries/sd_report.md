# SD report (agent sd)

Status: arbiter skeleton, design doc, SD.yaml and CPU tests done. Live CARLA dry run: see the last section.

## Built (all in `runners/sd/`, tests in `tests/test_sd_*.py`, 51 tests pass in the repo suite, 4 unrelated skips)
| part | file | state |
|---|---|---|
| deadline formula (speed, gap, TTC) | deadline.py | real, tested |
| phase detector (rules, hysteresis) + replay of SB/SC ticks.csv | phases.py | real, tested on stored SB and SC runs |
| profile source (profiling_rungs.csv, raw load_s, class_*_results.csv, optional orin_profiling.csv) | profile.py, network.py | real |
| decision table (YAML rows + computed feasibility choice, tie-break by cost placeholder) | table.py | real, tested |
| warm-standby switching manager (cold/loading/warm/active/draining, k_warm, gap and in-flight policies, switch accounting) | switching.py | real, tested |
| backends: FakeBackend, TcpBackend (runners/model_server.py and runners/fm/server.py wire format) | backends.py | Tcp tested against a stub socket server only |
| arbiter + logs (arbiter_ticks.csv, arbiter_switches.csv, arbiter_meta.json) | arbiter.py, arbiter_log.py | real; schema in docs/log_schema.md (Class D) |
| scripted driver, kinematic env, run loop | driver.py, loop.py | CPU full-drive test passes: FOLLOW -> EMERGENCY -> SURVEIL, no collision |
| CARLA dry-run runner | run_sd.py | written, import-checked |
| scenario + table config | configs/scenarios/SD.yaml | single map Town01 road 8, from OpenDRIVE (not the map API) |
| design | docs/sd_design.md | architecture, formulas, schemas, run plan, open questions |

## Findings while building
- Profiling files have p50/p95/p99, no p90: p95 used as a conservative p90.
- A rule "hazard in ROI and TTC < 12 s" flags every followed leader as an emergency; replaced by a required-deceleration rule.
- Replay on SB logs enters EMERGENCY only via the brake-command rule (gap about 93 m at 20 mph); on SC moving runs the detector flips a few times (SC controller brakes while the leader opens away).
- With k_warm = 2 the three-phase script cannot hold standby for the next phase while the handoff is pending; SD.yaml uses 3.
- Qwen grounding (3.1 s, 48 s load, 13.8 GB) never fits any control-loop deadline.

## Stubbed / emulated
Orin latencies (A6000 x 8, orin access blocked), YOLO11n and SimLingo profiles (estimates), accuracy metric (det_rate_visible, one scene), cost (placeholder), network (trace RTT p90 only), perception in the dry run (ground-truth gap).

## Open questions (ranked)
See docs/sd_design.md section 9: accuracy objective per phase; p95 vs p90; SimLingo as a rung; single-map re-geometry acceptable; cost model; Qwen grounding in surveil; hold vs drop in EMERGENCY.

## Live dry run (functional, timed=false, latency not for reporting)
Run `results/SD/SD_dry_wifi_dry1_093517` (git-ignored): CARLA Town01 on 2600 (3090 Ti), SB model server yolo11m on the A6000 without the lock (policy: only timed runs lock), all other backends FAKE, ground-truth gap as perception. The full scripted drive completed (exit 0, 490 frames): stages cruise, brake, wait, creep, station, done; phases FOLLOW, EMERGENCY, SURVEIL; switches yolo11m@edge -> yoloworld@edge (warm, 2 ms handoff, prewarmed). Logs written as specified: ticks.csv, arbiter_ticks.csv, arbiter_switches.csv, arbiter_meta.json (timed=false), events.json.
Found and fixed: the first activation of a blocking TcpBackend reported load_ms 0 (manager clock does not advance during a blocking load); load_ms now takes the backend's measured wall load.
Pending from the coordinator: switch the profile reader to p90 when w-pf lands total_p90_ms in profiling_rungs.csv (the reader already prefers `total_p90_ms` if the column exists) and replace the A6000 x 8 Orin emulation with `orin_profiling.csv` when it appears on main (reader supports it; neither is on main yet).

## Update: measured Orin and p90 (rebased on main)
- Profile reader uses `total_p90_ms` (p95 only as fallback); `device_orin` reads `orin_profiling.csv` (`placement_profile_source: measured_orin` in arbiter_meta). Orin YOLO11n/m, YOLO-World, GDINO tiny, Qwen3B rows are measured; SimLingo action-only is A6000 55/62 ms (33/40 ms model from sl_report + 22 ms preprocess) and Orin 173 ms (151 ms model + 22 ms preprocess estimate). Orin load times, YOLO11n on the A6000 remain estimates. Rungs without Orin rows (yolo11x, detr, gdino_base, qwen7b) are unavailable on the device. gdino_base added to the SURVEIL allow list.
- 72 tests pass, 4 skipped.
- Does YOLO11m@Orin satisfy EMERGENCY? Yes: predicted 24 ms (12.4 p90 + 12 overhead), fits down to the 40 ms floor; YOLO-World on the Orin (57 ms) fits 60 ms and wins EMERGENCY by det_rate_visible. Replay, before (A6000 x 8, p95) vs after (measured Orin, p90), wifi:

| phase | net | D ms | before (A6000 x8 Orin, p95) | after (measured Orin, p90) |
|---|---|---|---|---|
| FOLLOW | wifi | 60 | yolo11x@edge_a6000 48ms | yolo11x@edge_a6000 48ms |
| FOLLOW | wifi | 150 | yolo11x@device_orin 110ms | yolo11x@edge_a6000 48ms |
| FOLLOW | wifi | 250 | yolo11x@device_orin 110ms | yolo11x@edge_a6000 48ms |
| FOLLOW | wifi | 600 | yolo11x@device_orin 110ms | yolo11x@edge_a6000 48ms |
| FOLLOW | public_cloud | 60 | yolo11m@device_orin 69ms INFEAS | yolo11n@device_orin 20ms |
| FOLLOW | public_cloud | 150 | yolo11x@device_orin 110ms | yolo11n@device_orin 20ms |
| FOLLOW | public_cloud | 250 | yolo11x@device_orin 110ms | yolo11x@edge_a6000 210ms |
| FOLLOW | public_cloud | 600 | yolo11x@device_orin 110ms | yolo11x@edge_a6000 210ms |
| EMERGENCY | wifi | 60 | yoloworld@edge_a6000 50ms | yoloworld@device_orin 57ms |
| EMERGENCY | wifi | 150 | yoloworld@device_orin 122ms | yoloworld@device_orin 57ms |
| EMERGENCY | wifi | 250 | yoloworld@device_orin 122ms | yoloworld@device_orin 57ms |
| EMERGENCY | wifi | 600 | yoloworld@device_orin 122ms | yoloworld@device_orin 57ms |
| EMERGENCY | public_cloud | 60 | yolo11m@device_orin 69ms INFEAS | yoloworld@device_orin 57ms |
| EMERGENCY | public_cloud | 150 | yoloworld@device_orin 122ms | yoloworld@device_orin 57ms |
| EMERGENCY | public_cloud | 250 | yoloworld@device_orin 122ms | yoloworld@device_orin 57ms |
| EMERGENCY | public_cloud | 600 | yoloworld@device_orin 122ms | yoloworld@device_orin 57ms |
| SURVEIL | wifi | 60 | yoloworld@edge_a6000 50ms | yoloworld@device_orin 57ms |
| SURVEIL | wifi | 150 | yoloworld@device_orin 122ms | yoloworld@device_orin 57ms |
| SURVEIL | wifi | 250 | gdino_tiny@edge_a6000 202ms | gdino_tiny@edge_a6000 202ms |
| SURVEIL | wifi | 600 | gdino_base@edge_a6000 259ms | gdino_base@edge_a6000 259ms |
| SURVEIL | public_cloud | 60 | yolo11m@device_orin 69ms INFEAS | yoloworld@device_orin 57ms |
| SURVEIL | public_cloud | 150 | yoloworld@device_orin 122ms | yoloworld@device_orin 57ms |
| SURVEIL | public_cloud | 250 | yoloworld@device_orin 122ms | yoloworld@device_orin 57ms |
| SURVEIL | public_cloud | 600 | gdino_base@edge_a6000 421ms | gdino_base@edge_a6000 421ms |

- Second functional dry run (timed=false, no lock): `results/SD/SD_dry_wifi_dryorin_120421` (git-ignored). Real backend = `runners/orin/server_orin.py` with the YOLO11n TensorRT engine on the real Orin, started over ssh by `run_sd --orin` and reached over TCP; others FAKE (the yolo11m engine is not present on the Orin, hence yolo11n). Partial: 240 arbiter ticks, phases FOLLOW 133 / EMERGENCY 26 / SURVEIL 81, 237 frames served, round trip p50 86 ms / p90 91 ms / max 149 ms (includes pickle+zlib of the 800x600 frame and the LAN), real first-activation load 95 ms now logged (load_ms fix works), switch yolo11n@device_orin -> yoloworld@device_orin (fake, warm). The process was stopped by the 600 s timeout during the station stage, so `events.json` was not written for this run.

## Final caveats (Orin dry run)
- Partial run: stopped by the 600 s timeout during the station stage, so there is no `events.json` for `SD_dry_wifi_dryorin_120421`.
- The real backend was YOLO11n (TensorRT FP16), not YOLO11m, because the yolo11m engine was not present on the Orin.
- The measured 86 ms p50 round trip is dominated by pickle+zlib of the 800x600 frame and the client path, not by the model (about 8 ms) or the LAN (0.7 ms ping); it is not a latency figure for reporting (timed=false).
- No further process is started on the Orin (cc and orin agents use it until 14:45); no more dry runs. SD work is finished unless the H100 or real-Orin inputs change.

## Timed batch prep (decisions)
- static_phase = per-phase best fixed choice from the profile table at nominal deadlines (FOLLOW 500, EMERGENCY 150, SURVEIL 1000 ms), model changes only when the phase label changes, no prewarm, no deadline adaptation. Alternative reading (documented, not run): one single fixed choice for the whole drive, the best feasible under the tightest phase deadline.
- The trigger-arming fix (brake trigger armed 0.8 s after the leader is removed) is validated live for the first time in the first episode of the timed batch (timed=true).
- Orin tegrastats (`server.tegra` per connection) is read read-only after the episodes.

## Timed batch (wifi, 3 reps x 4 policies, timed=true)

Run: results/SD/timed1_wifi_1215_140318 (summary.csv, per-episode dirs, server logs), started 14:03, finished about 14:13, 12/12 episodes completed, lock held per episode (acquired immediately each time), JPEG framing, edge servers on the A6000 (yolo11m/11x/yoloworld), real Orin yolo11m TRT service on :10500. CARLA 2600 removed afterwards, no processes of mine left.

Trigger-arming fix: re-validated live in episode 1 and all later ones. No brake on the leader or on stale frames; every episode braked at the obstacle (trigger gap 93 to 110 m) and none collided.

Means over 3 reps (m = metres, from summary.csv):

| policy | min gap m | trigger gap m | min TTC s | switches | switch cost ms |
|---|---|---|---|---|---|
| arbiter | 71.5 | 109.4 | 4.69 | 1 | 2.0 |
| always_edge | 59.1 | 100.5 | 4.06 | 0 | 0 |
| always_device | 62.8 | 102.7 | 4.25 | 0 | 0 |
| static_phase | 61.4 | 102.8 | 4.16 | 1 | 3517.6 |

Rungs: FOLLOW arbiter/static_phase yolo11x@edge, EMERGENCY arbiter/static_phase yoloworld@edge (always_edge yolo11x, always_device yolo11m@orin), SURVEIL yoloworld@edge. EMERGENCY latency p90 about 104 to 117 ms (arbiter), 93 to 95 (device), 100 to 110 (edge). Deadline-miss rate 0.0 in all phases for all policies. No held or dropped frames, no cold switches except the static_phase phase switch, whose unprepared load cost 3.5 s versus 2 ms for the arbiter (warm standby, prewarm of next phase).

Reading and caveats:
- n=3 per policy, no collisions anywhere, so no safety difference can be claimed. The arbiter's larger min gap and trigger gap (earlier detection, yoloworld/yolo11x accuracy) are consistent across its 3 reps but the spread between always_edge reps (52 to 64 m) is as large as the policy gaps; treat as indicative only.
- Min gap is large because the trigger fires at about 100 m from the obstacle at 24 m/s cruise; the scenario is not near-critical at these speeds, so deadline misses did not occur. A harder variant (shorter sight range or higher speed) would be needed to stress the deadline formula.
- The Orin power proxy (server.tegra) was not collected.

## Near-critical scene (late-revealed obstacle), second timed batch

The first batch ("baseline scene") could not separate the policies, so the obstacle is now revealed late: it is spawned only when the bumper gap to the ego (24 m/s cruise) falls to 50 m (`--reveal-gap 50`; `reveal_gap_m` in the obstacle config; everything else unchanged). Full-brake stopping distance is about 41 m, so the margin left for perception plus switching plus network latency is only about 9 m (about 0.4 s). Runs: results/SD/nearcrit_wifi_1215_141510 and results/SD/nearcrit_5g_1215_142232 (12 episodes each, timed=true, JPEG, per-episode lock, 14:15 to 14:29). Raw results dirs are not tracked (results/SD is ignored); the numbers below come from their summary.csv.

Per policy, 3 reps (collisions, then per-rep lists; impact speed in m/s for the collided reps only):

| net | policy | collisions | min gap m | min TTC s | impact m/s | EMERG miss rate | EMERG p90 ms | switch ms |
|---|---|---|---|---|---|---|---|---|
| wifi | arbiter | 0/3 | 2.8, 3.2, 2.1 | 0.80, 0.86, 0.70 | - | 0.75 | 92 | 4.0 |
| wifi | always_edge | 0/3 | 3.0, 2.5, 2.9 | 0.82, 0.74, 0.81 | - | 0.76 | 98 | 0 |
| wifi | always_device | 2/3 | -0.11, 0.51, -0.12 | 0.00, 0.39, -0.04 | 5.4, 2.4 | 0.74 | 90 | 0 |
| wifi | static_phase | 1/3 | -0.13, 1.18, 1.47 | -0.13, 0.55, 0.59 | 1.0 | 0.76 | 98 | 3517.6 |
| 5g | arbiter | 2/3 | -0.11, -0.12, 0.25 | -0.15, -0.21, 0.19 | 0.7, 0.6 | 0.75 | 92 | 4.0 |
| 5g | always_edge | 1/3 | 0.01, -0.03, 0.93 | 0.01, 0.06, 0.51 | 0.2 | 0.68 | 157 | 0 |
| 5g | always_device | 1/3 | 0.09, -0.12, 0.16 | 0.10, -0.27, 0.15 | 0.4 | 0.75 | 90 | 0 |
| 5g | static_phase | 2/3 | -0.11, 0.90, -0.13 | -0.13, 0.51, -0.33 | 0.8, 0.4 | 0.57 | 151 | 2537.9 |

FOLLOW miss rate about 0.01 and SURVEIL 0.0 for all policies. Rungs in EMERGENCY: arbiter picked yolo11m@device_orin on both networks (its feasible choice under the clipped 40 ms deadline), always_edge yolo11x@edge, static_phase yoloworld@edge.

Reading:
- wifi: the scene separates the policies. Edge-heavy choices and the arbiter never collided (min gap 2.1 to 3.2 m); always_device collided in 2 of 3 (impact 5.4 and 2.4 m/s) and static_phase in 1 of 3. The arbiter's wifi advantage over always_device comes from earlier detection (trigger gap 41.7 versus 40.5 m is small; the larger effect is on the brake timing), but n=3, so this is suggestive, not significant.
- 5g: the longer, more variable RTT (p90 54 ms) turns all four policies marginal: every policy has at least one collision, impacts are low (0.2 to 0.8 m/s). The arbiter collided 2 of 3 on 5g although it was the best on wifi, so on this evidence the arbiter does not beat the baselines on 5g. The deadline formula picks yolo11m@orin for EMERGENCY on both networks (the only rung feasible under d_min = 40 ms) and does not adapt to the network because the Orin path has no RTT; on 5g the extra variance is in the shared trigger frame timing, not in the model latency.
- The EMERGENCY deadline-miss rate is about 0.75 for all policies: once the obstacle is close, slack is negative and the deadline is clipped to d_min = 40 ms, which no rung meets (p50 on the Orin is above 40 ms end to end). So the miss rate does not discriminate here; the safety metrics do. Best-effort latency, not feasibility, decides the outcome in this scene.
- Weak points to state in the paper: n=3 per cell; collisions occur at gaps within one control step of zero (min gap -0.13 to 0.25 m), so single-frame timing dominates; the reveal is a spawn, not a physical occlusion; one reveal distance only.

## Orin power proxy (server.tegra, read-only fetch)

Copied results/SD/orin_tegra/run_*/server.tegra (read-only scp from nesl@172.17.13.100:claspr/state/yolo11m_trt, including a 1-line ls) and averaged the tegrastats samples that fall inside each episode's wall-clock window (results/SD/orin_tegra/orin_power.csv). Episode means (mW):

| scene | policy | VIN_SYS_5V0 (board) | VDD_GPU_SOC | VDD_CPU_CV |
|---|---|---|---|---|
| baseline, wifi | always_device (3 reps) | 3603, 3608, 3605 | 6718, 6692, 6685 | 1607, 1603, 1594 |
| near-critical, wifi | always_device (3 reps) | 3598, 3592, 3601 | 6690, 6674, 6696 | 1589, 1592, 1600 |
| near-critical, wifi | arbiter (3 reps, Orin only about 15% of frames) | 3303, 3326, 3330 | 5096, 5188, 5223 | about 1590 |
| near-critical, 5g | always_device | 3599, 3599, 3599 | 6694, 6679, 6699 | about 1594 |
| near-critical, 5g | arbiter | 3322, 3323, 3309 | 5193, 5198, 5145 | about 1595 |

The baseline-scene arbiter and static_phase episodes never used the Orin (no samples). Always-device draws about 3.6 W board and 6.7 W GPU+SoC (the GPU+SoC rail reading is the larger of the two, so the rails are not additive); the arbiter, which used the Orin in EMERGENCY only, draws about 0.3 W board and 1.5 W GPU+SoC less. Caveats: this is a whole-episode window mean (it includes the idle service while the service stays loaded), the Orin service was also idle between episodes, and the idle baseline of the service was not measured, so these are proxies for relative energy, not absolute inference energy.
