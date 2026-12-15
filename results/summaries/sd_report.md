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

## Live dry run
NOT run. First the 3090 Ti was full (four CARLA servers); when memory freed a CARLA on 2600 started, but the A6000 lock stayed contended by other agents' runs for more than 10 min, so the run was cancelled and CARLA 2600 removed. Command when memory frees (under the lock, after `runners/launch_carla.sh 2600 0`):
`runners/gpulock.sh python -m runners.sd.run_sd --carla-port 2600 --net wifi --label dry1`
