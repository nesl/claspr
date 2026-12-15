# SD: composite scenario and arbiter (design, status of the skeleton)

Code: `runners/sd/`. Config: `configs/scenarios/SD.yaml`. Logs: `docs/log_schema.md`, section Class D.
Tests: `tests/test_sd_*.py` (CPU only, synthetic inputs, plus replay on real SB/SC logs when `results/` is present).

## 1. Scenario

One drive on one map (Town01), no world reload. Three phases in a fixed script; the arbiter does not know the
script, it sees speed, gap, detections and a coarse scenario `zone` prior.

| phase | borrowed from | what happens | what the arbiter should do |
|---|---|---|---|
| follow | SC (Town01, ego lane, leader 30 m ahead) | ego follows a slow leader (5 m/s); the leader turns off (removed) at y = 240 | cheap/accurate rung, relaxed deadline |
| obstacle | SB (static car, SB brake ramp) | ego cruises at 14 m/s, a static car appears ahead in the lane; ego must stop | fast rung, tight deadline, switch ahead of the event |
| surveil | SA (approaching vehicle seen by a stationary camera) | obstacle removed (Ch3 destroyed it on brake), ego creeps to a station, parks; a car drives toward it from 123 m in the oncoming lane | accurate / grounding rung, long deadline |

Geometry (CARLA coordinates; one straight road, 309 m): Town01 road 8 runs along x = 394.3 from y = 318.5 down to
y = 9.7 (OpenDRIVE of `carlasim/carla:0.9.15`, two arcs shorter than 1 m, lane width 4 m). Ego lane centre x = 396.3
(SC spawns at x = 396), oncoming lane x = 392.3.

| item | position |
|---|---|
| ego spawn | (396.3, 312), yaw -90 |
| leader | 30 m ahead, 5 m/s, removed at y = 240 |
| obstacle | (396.3, 150), tesla model3, physics off, same lane |
| station | y = 135, ego parks facing -y |
| target | spawns at (392.3, 12) yaw +90, 10 m/s, run ends at 10 m (3D) |

Why a single map: SA is on Town02 and SB on Town05; reloading the world mid-run costs seconds and would be mixed into
every switch measurement. The straight road 8 gives about 300 m, enough for 10 s follow + 5 s emergency + 12 s watch.
Choice made from the OpenDRIVE file (CPU only, no GPU). It has NOT been confirmed with the CARLA map API (the 3090 Ti
holds four other CARLA servers, a fifth would not fit): confirm with `map.get_waypoint` in the first live run
(road id 8, lane -1 centre x about 396.3, no junction between y = 20 and y = 310).
Departures from the sources: the SA camera is mounted on the moving ego (SA: static roadside), the target
approaches in the oncoming lane (SA: same lane as the camera line), and the SA approach is 123 m instead of 140 m.

## 2. Architecture

```
                 +--------------------+     PhaseInputs(t, ego_speed, gap, target_speed,
 CARLA / KinEnv -> driver (SDDriver)   |      n_dets, hazard_in_roi, brake_cmd, ctx{zone})
   obs, frames   +----------+---------+
                            |                      
                            v                      
                  +-----------------+   phase    +-------------------+  deadline_ms
                  | PhaseDetector   | ---------> | deadline.py       | -----------+
                  | (rules+hyst.)   |            | (speed, gap, ttc) |            |
                  +-----------------+            +-------------------+            v
                                                                        +-------------------+   profiles
   NetworkState (profile name, RTT p90) ------------------------------> | DecisionTable     | <-- profiling_rungs.csv
                                                                        | rows -> computed  |     class_*_results.csv
                                                                        +---------+---------+     orin_profiling.csv
                                                           (rung, placement)      |
                                                                                  v
                  +-------------------------------------------------------------------+
                  | SwitchManager: slots cold/loading/warm/active/draining, k_warm,   |
                  | request(), prewarm(), route(), gap and in-flight policies         |
                  +---------+----------------------+---------------------+-----------+
                            |                      |                     |
                       TcpBackend             TcpBackend            FakeBackend
                    (model_server.py,      (fm/server.py,         (tests, dry run)
                     port A, YOLO)          port B, VLM)
                            |
                  ArbiterLogger -> arbiter_ticks.csv, arbiter_switches.csv, arbiter_meta.json
```

Modules (`runners/sd/`): `deadline.py`, `phases.py`, `profile.py`, `network.py`, `table.py`, `backends.py`,
`switching.py`, `arbiter.py`, `arbiter_log.py`, `build.py` (assemble from SD.yaml), `driver.py` (scripted driver and
`KinEnv`), `loop.py` (run loop and `ticks.csv`), `run_sd.py` (CARLA dry run).

## 3. Deadline formula (`deadline.py`)

```
v_close = max(ego_speed - target_speed, 0)            (target_speed = 0 for a static obstacle)
d_stop  = v_close^2 / (2 * decel)
slack_s = (gap - d_stop - margin) / v_close           time until braking has to start
D       = clip(alpha * slack_s * 1000, d_min, d_max)  ms
```
D is the budget for the whole perception-to-actuation latency of one frame (frame age at send, client overhead,
uplink, model, downlink). `alpha` (0.5) keeps half of the slack for actuation and the brake ramp. If nothing is
closing (v_close < 0.3 m/s or no target) D = `d_max` of the phase. Per phase parameters are in SD.yaml
(`arbiter.deadline`: EMERGENCY decel 6, margin 3, d in [40, 250] ms; FOLLOW decel 4, margin 5, [80, 500];
SURVEIL [100, 1000]). The in-lane gap only: the oncoming target of the surveil phase is not a collision threat and is
passed in `ctx.watch_dist_m`, not as the gap.
Example (14 m/s, static obstacle, decel 6, margin 3, EMERGENCY bounds): gap 40 m -> d_stop 16.3 m, slack 1.48 s,
D = 738 ms capped to 250 ms; gap 25 m -> slack 0.40 s, D = 202 ms; gap 20 m -> slack 0.05 s, D = 40 ms (floor).

## 4. Phase detector (`phases.py`)

Interface: `PhaseDetector.update(PhaseInputs) -> label`, `reset()`. Labels FOLLOW, EMERGENCY, SURVEIL.
`RuleDetector` (default), priority EMERGENCY > SURVEIL > FOLLOW:

| transition | rule |
|---|---|
| to EMERGENCY | for `enter_n` (2) consecutive inputs: ttc < 4 s, or the deceleration needed to stop 3 m short of the target > 3 m/s^2, or (hazard detection in the ROI and gap < 15 m and closing), or brake command >= 0.8 while moving. No dwell requirement (safety). |
| EMERGENCY exit | calm (ttc > 8 s or stopped) and not in danger for `exit_hold_s` (1 s), and dwell >= `min_dwell_s` (2 s); goes to SURVEIL if `ctx.zone == surveil`, else FOLLOW |
| to SURVEIL | `ctx.zone == surveil`, or (no zone prior) speed < 2 m/s with no target within 40 m for 2 s; leave when zone changes or speed > 4 m/s (no zone) |
| to FOLLOW | otherwise |

The required-deceleration rule replaced an earlier "hazard in ROI and ttc < 12 s" rule, which flagged every followed
leader as an emergency (found in the first kinematic run).
`ReplayDetector` feeds logged `ticks.csv` rows (SB/SC schema: `sim_time, ego_speed, bumper_gap, tgt_speed, brake,
detections`) through any detector; tests replay real SB runs (one transition FOLLOW -> EMERGENCY at the brake
event, gap about 93 m at 20 mph, found through the brake-command rule) and SC moving runs. Known weakness: on SC
moving runs (leader opening away at 15 m/s, controller brakes at 0.5 to 1.0) the detector flips between FOLLOW and
EMERGENCY a few times, because the SC pipeline brakes hard when the leader is far; not tuned further.

## 5. Decision table (`table.py`, `profile.py`)

Schema (YAML key `decision_table` in SD.yaml, loadable stand-alone with `DecisionTable.from_yaml`):

```yaml
decision_table:
  defaults: {overhead_ms: 12.0, safety: 1.0, acc_tie_eps: 0.02, validate_rows: true, accuracy_metric: det_rate_visible}
  placements:                      # name: link local|remote, cost_factor (placeholder energy/GPU cost), source a6000|orin
    device_orin: {link: local,  cost_factor: 0.6, source: orin, fallback_scale: 8.0, extras_scale: 8.0}
    edge_a6000:  {link: remote, cost_factor: 1.0, source: a6000, port: 10000}
    cloud:       {link: remote, cost_factor: 1.5, source: a6000, port: 10100}
  rungs:                           # rungs missing in the CSVs, or cold_start/load overrides
    - {rung: yolo11n, placements: [...], lat_p50_ms: 4, lat_p90_ms: 5, gpu_mem_mb: 120, accuracy: {det_rate_visible: 0.12}}
  phase_accuracy: {EMERGENCY: {simlingo_action_only: 0.0}}   # accuracy priors overriding the CSV
  rung_allow: {EMERGENCY: [yolo11n, yolo11m, yolo11x, yoloworld]}
  rows:                            # first match wins; phase / network may be "*"; deadline_ms is [lo, hi)
    - {phase: EMERGENCY, network: wifi, deadline_ms: [60, 250], rung: yolo11x, placement: edge_a6000}
```

Feasibility rule: `pred = lat_p90 * safety + RTT_p90(network, remote placements only) + overhead_ms <= D`.
Choice: highest accuracy among feasible candidates; candidates within `acc_tie_eps` of the best are tie-broken by
cost = gpu_mem_mb / 1000 * placement cost_factor (PLACEHOLDER for energy/GPU cost), then lower predicted latency.
Nothing feasible: the fastest candidate is returned with `feasible = false`. A matching explicit row is used only if
it is feasible (`validate_rows`), else the computed choice (`computed_fallback`). `compile_rows` materialises the
computed choice on a (phase x network x deadline) grid, for review.

Profile source: `profiling_rungs.csv` (p50/p95/p99, no p90: `lat_p90` = p95, an upper bound, stated in the code),
`profiling/raw/all_<rung>.json` (`load_s`: yolo 1.4 s, yoloworld 3.5 s, gdino_tiny 2.8 s, detr 2.3 s, qwen3b 48 to 49 s),
`class_*_results.csv` (loaded as tier-level context, not used for ranking), `orin_profiling.csv` (optional, same
columns as `profiling_rungs.csv`; does not exist: Orin access is blocked, see `results/summaries/orin_report.md`).
Until it exists the `device_orin` placement is EMULATED: A6000 latency x 8 (Ch3 Orin YOLO11m server time 72 ms incl.
13 ms sleep vs 7 ms on the A6000), flagged in `arbiter_meta.json`. Cold start: 630 ms first YOLO inference
(`docs/internal/ch3_errata.md`).

Example outputs with the current profiles and `overhead 12 ms` (RTT p90: wifi 24 ms, 5g 54 ms, public_cloud 186 ms):

| phase | net | D = 100 ms | D = 250 ms | D = 600 ms |
|---|---|---|---|---|
| FOLLOW | wifi | yolo11x @ edge (48 ms) | yolo11x @ orin* (111) | yolo11x @ orin* |
| EMERGENCY | wifi | yoloworld @ edge (50) | yoloworld @ orin* (123) | same |
| EMERGENCY | public_cloud | yolo11m @ orin* (69) | yoloworld @ orin* | same |
| SURVEIL | wifi | yoloworld @ edge | gdino_tiny @ edge (205) | gdino_tiny @ edge |
| SURVEIL | public_cloud | yolo11m @ orin* | yoloworld @ orin* | gdino_tiny @ edge (367) |

(* emulated Orin, superseded by section 10; the tie-break prefers it because of the placeholder cost factor 0.6. The Qwen grounding rung
(3.1 s p50) never fits; it needs a surveil deadline above 3 s or an asynchronous use.)

## 6. Warm-standby switching (`switching.py`, `backends.py`)

Slot states per `rung@placement`: COLD -> LOADING -> WARM -> ACTIVE -> DRAINING -> WARM or COLD. `k_warm` (3 in
SD.yaml) bounds resident slots; the least recently used WARM slot is evicted for a new load.
`request(key)`:
1. already active/pending: no-op;
2. target WARM: handoff only (`handoff_ms`, 2 ms);
3. target COLD: evict if needed, `begin_load`; ready at `t_load0 + load_ms`; then handoff.
Policies (`SwitchPolicy`): `gap_policy` while a switch is pending: `continue_old` (old model serves until the
handoff; no service gap; needs both resident), `hold` (no inference, caller holds its last command, frames counted
as `frames_held`), `drop` (frames discarded, `frames_dropped`); `free_old_on_load` unloads the old model before the
load (memory bound: a 13.8 GB VLM beside others). `inflight_policy`: `drain` (old slot goes DRAINING until its
frames are answered) or `drop` (counted `inflight_dropped`; late replies come back flagged `stale`).
`prewarm(key)` loads a standby without switching; the arbiter prewarms (a) the choice for `next_phase` on phase
entry and (b) the choice for a phase named by `zone_prewarm` when the scenario zone prior changes (hazard zone
entered while still following). Each switch writes a `SwitchEvent`: request, ready, active times, `load_ms`,
`duration_ms`, `service_gap_ms`, held/dropped/in-flight counts, reason.
Backends: `FakeBackend` (latency, jitter, load time, cold-start extra, optional real sleeping, failure injection) and
`TcpBackend` (connect + warm-up frames to a running `runners/model_server.py` or `runners/fm/server.py`, one
connection per backend, same wire format as `runners/framing.py`). Those servers are started outside the arbiter,
one port per rung/placement; the SB server exits after a brake reply and accepts one connection, so it must run
with a non-firing trigger (`--trigger frames_3 --k 1000000`) as the dry run does.

## 7. Real versus stubbed

| part | state |
|---|---|
| deadline formula, phase detector, decision table, profile reader, switching state machine, logger | real, unit tested |
| replay of SB/SC `ticks.csv` through the detector | real (tested on stored runs) |
| `TcpBackend` | real code, tested against a stub socket server; used live only in the dry run |
| model load times | real measured numbers (profiling raw json); in the switching manager the load is simulated by the Fake backend unless the server is started by the arbiter (not yet: servers are pre-started) |
| Orin (`device_orin`) latencies | EMULATED (A6000 x 8), real table missing |
| YOLO11n, SimLingo action-only profiles | ESTIMATES in SD.yaml (not profiled on this stack), SimLingo from the integration doc (75 ms model + 22 ms preprocess) |
| accuracy | only `det_rate_visible` / `mean_iou_visible` from the SA-geometry profiling frames (A6000, one scene); not phase specific. SimLingo has no detection accuracy; its `phase_accuracy` is a prior |
| energy/GPU cost | placeholder (peak GPU memory x factor) |
| network | RTT p90 from the existing traces; no live RTT estimation, no bandwidth/payload term |
| perception in the dry run | ground-truth gap; served detections are not fed back |
| FM server (`runners/fm/server.py`) as backend | wire compatible, not exercised live |
| SimLingo as backend | not wired (needs its own server and a control path, not a detection reply) |
| SD geometry | from OpenDRIVE, not from the map API |

## 8. Run plan for the first live SD run

1. Lock `/tmp/claspr_a6000.lock` for the whole run (server start, CARLA scene, run). CARLA on the 3090 Ti
   (`runners/launch_carla.sh <port> 0`), model servers on the A6000 (`CUDA_VISIBLE_DEVICES=1`).
2. Map check (2 min, no GPU compute beyond the CARLA server): road 8, lane centres, no junction, confirm spawn and
   obstacle positions; adjust SD.yaml.
3. Dry run (`python -m runners.sd.run_sd`): real backend yolo11m, fakes elsewhere; check `arbiter_ticks.csv`,
   `arbiter_switches.csv`, `ticks.csv` join and sim/wall ratio.
4. Real servers: yolo11n (or yolo11m), yolo11x, yoloworld (`runners/fm/server.py`), gdino_tiny, each on its own port,
   all warm (about 4 GB total; Qwen3B is 13.8 GB and stays out of the first run).
5. Perception coupling: feed `hazard_in_roi` and the perceived gap from the served detections (SB trigger) instead of
   ground truth; brake on the detection trigger.
6. Arms (3 reps each, same seeds): fixed rung/placement (yolo11x edge, yolo11m device-emulated), arbiter with
   `continue_old` and with `hold`, cold versus prewarmed. Networks: wifi, 5g, public_cloud.
7. Metrics: stop gap and collision (SB safety fields), time first detection to brake, per-phase deadline miss rate
   (`deadline_met`), switch durations and held/dropped frames, first-detection distance of the target (SA), phase
   detector lag versus the scripted event times.

## 9. Open questions for the user

1. Accuracy objective per phase: is `det_rate_visible` (or first-detection distance) the right ranking, or should
   EMERGENCY rank by braking latency/stop gap and SURVEIL by speed-estimation error? The current ranking makes
   YOLO-World win everywhere it fits.
2. Is `p95` as the p90 proxy acceptable, or should the profiling be re-run to store p90?
3. Should SimLingo be a rung in this arbiter (it replaces perception and control, so its output is an action, not a
   detection)? If yes it needs a separate control path in the driver.
4. Is the single-map composite on Town01 (instead of reusing each scenario's own map) acceptable, with the SA phase
   re-geometried (ego-mounted camera, oncoming target, 123 m)?
5. Cost model: what is the energy/GPU cost to rank by (Orin power from tegrastats, A6000 board power, cloud price)?
6. Is the surveil phase meant to include the Qwen grounding rung (3 s latency, 13.8 GB, 48 s load)? Then it needs an
   asynchronous (non control-loop) use and a memory budget decision.
7. Should the switch policy under memory pressure (`hold` versus `drop`) follow the controller's behaviour in
   the phase (hold last command is unsafe in EMERGENCY)?

## 10. Update: measured Orin and p90 (after main brought `orin_profiling.csv` and p90 columns)

The profile reader now uses `total_p90_ms` (p95 only as fallback) and the `device_orin` placement reads the real
`results/summaries/orin_profiling.csv` (`source = measured_orin`, written to `arbiter_meta.json` as
`placement_profile_source`). Orin rung names are mapped (`yolo11m_trt -> yolo11m`, `yolo11n_trt -> yolo11n`,
`yoloworld_x -> yoloworld`); the PyTorch YOLO variants are ignored. Rungs without an Orin row (yolo11x, detr,
gdino_base, qwen7b) are unavailable on the device. YOLO11n is now measured on the Orin (7.9 / 8.6 ms p50 / p90, TensorRT FP16).
SimLingo action-only: A6000 model 33 / 40 ms (p50 / p90, merged LoRA + sdpa + compile, `sl_report.md`) + 22 ms preprocess
= 55 / 62 ms; Orin 151 ms model (merge + sdpa, no compile) + 22 ms preprocess ESTIMATE = 173 ms. Orin load times and
YOLO11n on the A6000 remain estimates.

Measured Orin latencies (p50 / p90 ms): yolo11n 7.9 / 8.6, yolo11m 11.7 / 12.4, yoloworld 44.0 / 45.5,
gdino_tiny 590 / 593, qwen3b decision 508 / 510, qwen3b grounding 10269 / 10274.

Replay of the decision table (wifi RTT p90 24 ms, `overhead 12 ms`), before (A6000 x 8 emulation, p95) versus after
(measured Orin, p90). `pred` is the predicted latency incl. overhead and RTT; INFEAS means nothing fits:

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

Reading:
- YOLO11m on the Orin is predicted at 24 ms (12.4 + 12 overhead): it satisfies every EMERGENCY deadline down to the
  40 ms floor, where the emulation put it at 69 ms and made EMERGENCY at 60 ms on public_cloud infeasible. With real
  numbers YOLO-World on the Orin (45.5 + 12 = 57 ms) fits a 60 ms deadline and, being more accurate by the
  `det_rate_visible` ranking, wins EMERGENCY everywhere, locally, independent of the network.
- FOLLOW: YOLO11x no longer exists on the device, so it runs on the edge (48 ms on wifi) at relaxed deadlines; on public_cloud
  with D < 210 ms the device YOLO11n (20 ms) is chosen. The emulation had put YOLO11x on the device at 110 ms.
- SURVEIL: unchanged at long deadlines (GDINO tiny / base on the edge); at short deadlines the device YOLO-World replaces the edge one.
- Qwen3B on the Orin (508 ms decision, 10.3 s grounding) and GDINO tiny (590 ms) never fit a control-loop deadline on the device.

## 11. Timed episode protocol (arbiter versus baselines)

Goal: first timed SD episodes, wifi, 3 reps of each of 4 policies (12 episodes), `timed=true`.

| policy | definition |
|---|---|
| arbiter | decision table per phase and deadline, sticky, prewarm of the next phase's model (`runners/sd/policies.py`) |
| always_edge | yolo11x on the edge A6000 for the whole drive (config `arbiter.policies.always_edge`) |
| always_device | yolo11m TensorRT on the real Orin for the whole drive (`always_device`) |
| static_phase | best fixed choice per phase from the same profile table at a nominal deadline per phase (FOLLOW 500, EMERGENCY 150, SURVEIL 1000 ms); changes model only when the phase label changes, no prewarm, no deadline adaptation (interpretation of "best static per phase"; a single fixed best-for-the-tightest-deadline choice is the alternative) |

All policies load their first model before the episode starts (warm start). Live rungs: edge yolo11m, yolo11x, yoloworld
(`runners/sd/server.py`, persistent, started once by `run_batch`), device yolo11m TRT (Orin service on :10500, `runners/orin/service.py`
via `svc.sh`; must run with `--trigger frames_3 --k 1000000` or the client reconnects after every brake reply, which the TCP backend
handles but costs a reconnect). Edge placement gets the wifi RTT trace (sleep RTT/2 each way inside the backend, so the measured latency
includes it); the device placement is the real LAN, no emulation. Cold-load cost of a non-resident model is emulated as the measured
`load_s` (the server processes stay resident; the manager clock waits `load_ms` before a slot becomes WARM).

Procedure: `flock -x /tmp/claspr_a6000.lock python -m runners.sd.run_batch --live --net wifi --reps 3` holds the lock for the whole batch
(servers, CARLA scene, episodes). Episodes are rep-major with the policy order rotated each rep. Each episode reloads Town01, spawns the
scripted scene (`SD.yaml`), warm-starts the policy's model, runs at 10 Hz wall clock until the target is within 10 m (or 90 s).
Perception coupling: the served detections decide (hazard in ROI, 2 hits within 0.5 s triggers the brake, as SB); the in-lane gap given
to the phase detector and deadline formula is ground truth (stand-in for a range sensor). Only one frame in flight (synchronous), newest
frame each tick.

Per-episode outputs (`results/SD/<batch>/<policy>_<net>_rep<k>/`): `ticks.csv`, `arbiter_ticks.csv`, `arbiter_switches.csv`,
`arbiter_meta.json`, `events.json`, `run_meta.json`; batch `summary.csv` from `runners/sd/metrics.py`:
collided, min gap to the obstacle, min TTC, impact speed, stop gap, brake trigger gap and time, per phase (n ticks, deadline miss rate,
latency p50/p90, rungs used), number of switches, total switch duration, service gap, held and dropped frames, cold switches.
Energy proxy: tegrastats on the Orin per connection (`server.tegra`, 200 ms) for the device policy; GPU power on the A6000 via nvidia-smi
sampling is not part of the first batch.

Known limits of the first batch: wifi only; 3 reps (no confidence intervals beyond min/max); the phase detector sees ground-truth gap;
JPEG framing is available (`run_batch --framing jpeg`, TCP backend uses `runners.framing.pack(msg, framing="jpeg")`; persistent servers must be
started after that change, the Orin service must be restarted by the orin agent); a rung run on a different Python env (yoloworld) is only
available if it loads in the env of `run_batch`.

## 12. First timed results

First timed batch (wifi, 3 reps x 4 policies, JPEG, per-episode A6000 lock) completed 12/12 with no collisions and no deadline misses; see results/summaries/sd_report.md. `run_batch --lock-per-episode` takes the lock around server start and each episode.

## 13. Near-critical scene

`run_batch --reveal-gap 50` spawns the obstacle only when the bumper gap reaches 50 m (obstacle config `reveal_gap_m`). It separates policies where the baseline scene (obstacle visible from about 100 m) did not. Results, deadline-miss caveat and the Orin power proxy are in results/summaries/sd_report.md.

## 14. EMERGENCY rule (policy `arbiter`) and the reveal-gap sweep

Policy names: `arbiter` is the new rule, `arbiter_v0` is the first arbiter (table lookup per phase: EMERGENCY picks the rung with the highest `det_rate_visible` that meets the deadline). Both are identical in FOLLOW and SURVEIL; they differ only in EMERGENCY (the new rule ignores explicit EMERGENCY table rows).

Rule (runners/sd/table.py `expected_brake_ms`, `compute_emergency`): for every candidate (rung, placement) allowed in EMERGENCY,

    T = L90 + RTT90 + overhead                          service p90 incl. preprocessing, network p90 (remote placements), client overhead 12 ms
      + (k-1) * I90                                     the trigger needs k=2 positives; I90 = max(frame period 100 ms, L90 + RTT90 + overhead)
      + w_rel * (1/q - 1) * I90                         expected wait for a positive frame, q = per-frame hit rate at the emergency range
      + w_ph * phantom_rate(rung)                       reliability penalty for false positives (w_ph = 1000 ms per unit rate)

q: if the planned emergency range (60 m) is within the rung's r50 (car, results/summaries/phantom_brake.md: yolo11m 90, yolo11x 100, yoloworld 140 m; yolo11m on the Orin 90 m) q = 0.5 (r50 only says at least half of the frames hit); beyond r50 or without r50, q = the whole-range `det_rate_visible` (floor 0.05). phantom_rate = phantom A rate with car obstacles, 0 for yolo11m/x and yoloworld (0 of 20/50/18 braked runs); the person rates (yoloworld 0.17) are not used because the scene obstacle is a car. All constants are in SD.yaml `decision_table.defaults` (weights are placeholders, not tuned). The choice is the minimum T among candidates that meet the deadline (pred latency <= D); if none meets it, the minimum T overall (flagged infeasible). Ties broken by cost.

Because every rung is within its r50 at 60 m, the reliability terms are equal across rungs and the rule reduces to the lowest latency: yolo11m on the Orin (no RTT) wins at every deadline on wifi and 5g, whereas arbiter_v0 picks yoloworld@edge whenever its 50 ms predicted latency fits the deadline. The rule differs only when the planned range exceeds a rung's r50 (unit test) or phantom rates are non-zero.

Decision replay (timed table, EMERGENCY, deadline x network):

| net | deadline ms | arbiter (rule) | T_brake ms | feasible | arbiter_v0 |
|---|---|---|---|---|---|
| none | 40 | yolo11m@edge_a6000 | 219 | True | yoloworld@edge_a6000 |
| none | 60 | yolo11m@edge_a6000 | 219 | True | yoloworld@edge_a6000 |
| none | 80 | yolo11m@edge_a6000 | 219 | True | yoloworld@edge_a6000 |
| none | 100 | yolo11m@edge_a6000 | 219 | True | yoloworld@edge_a6000 |
| none | 150 | yolo11m@edge_a6000 | 219 | True | yoloworld@edge_a6000 |
| none | 250 | yolo11m@edge_a6000 | 219 | True | yoloworld@edge_a6000 |
| wifi | 40 | yolo11m@device_orin | 224 | True | yolo11m@device_orin |
| wifi | 60 | yolo11m@device_orin | 224 | True | yoloworld@edge_a6000 |
| wifi | 80 | yolo11m@device_orin | 224 | True | yoloworld@edge_a6000 |
| wifi | 100 | yolo11m@device_orin | 224 | True | yoloworld@edge_a6000 |
| wifi | 150 | yolo11m@device_orin | 224 | True | yoloworld@edge_a6000 |
| wifi | 250 | yolo11m@device_orin | 224 | True | yoloworld@edge_a6000 |
| 5g | 40 | yolo11m@device_orin | 224 | True | yolo11m@device_orin |
| 5g | 60 | yolo11m@device_orin | 224 | True | yolo11m@device_orin |
| 5g | 80 | yolo11m@device_orin | 224 | True | yoloworld@edge_a6000 |
| 5g | 100 | yolo11m@device_orin | 224 | True | yoloworld@edge_a6000 |
| 5g | 150 | yolo11m@device_orin | 224 | True | yoloworld@edge_a6000 |
| 5g | 250 | yolo11m@device_orin | 224 | True | yoloworld@edge_a6000 |

terms (wifi): rung@placement: latency+net, I90, q, k-wait, miss-wait, phantom, T
  yolo11m@edge_a6000: 43.5 100.0 q=0.50 100 100 0 T=244
  yolo11x@edge_a6000: 48.7 100.0 q=0.50 100 100 0 T=249
  yoloworld@edge_a6000: 50.2 100.0 q=0.50 100 100 0 T=250
  yolo11m@device_orin: 24.4 100.0 q=0.50 100 100 0 T=224

The sweep (runners/sd/run_sweep.py): reveal gap {45,50,55,60} m x network {wifi,5g} x policy {arbiter, arbiter_v0, always_edge, always_device, static_phase} x 5 reps, trigger time_window_rate (k=2, W floor 0.5 s), rep-major, a seeded shuffle of the cells inside each rep, JPEG framing. Each episode holds the Orin lock (only for policies that can use the real Orin: arbiter, arbiter_v0, always_device; the Orin yolo11m TRT service is started by svc.sh inside that lock and stopped after the episode) and then the A6000 lock; 60 s yield between episodes; resumable (`--resume`). Reused from the earlier near-critical batches: 50 m, reps 1 to 3 for arbiter_v0 (the old `arbiter`, same code), always_edge, always_device, static_phase (trigger time_window W=0.5 s, which equals time_window_rate while the p90 inter-result interval stays below 0.42 s); they are not rerun. Orin runs always use the real LAN, so wifi and 5g only differ for edge placements (emulated RTT).
