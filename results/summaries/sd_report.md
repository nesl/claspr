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
