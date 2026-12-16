# SD final sweep: screen, pick, sweep (prep, nothing here has run on CARLA yet)

Everything below is additive: the tonight sweep (`classic` scene, policies arbiter / arbiter_v0 / always_edge / always_device / static_phase, nets wifi / 5g) is reproduced by the defaults. New behaviour is selected by flags: `--scene conflict_v1`, net `dynamic`, policy `best_single_static`, `--extra-infra`.

## 1. best_single_static (baseline: the best single fixed choice, chosen empirically)

`runners/sd/screen.py` (= `run_sweep --screen`) runs every single fixed `(rung, placement)` of `SD.yaml screen.choices` as policy `fixed:<rung>@<placement>` on the SD scene, once per network condition (wifi, 5g, dynamic) at reveal gap 50 m (config `screen.reveal_gap_m`, `screen.reps`), then writes `results/SD/screen_best_single.json`: the screen table (n, collisions, mean min TTC, mean time-to-brake, mean uplink bytes per choice and network) and the chosen choice per network. The sweep policy `best_single_static` reads that file and plays, for the episode network, the chosen choice for the whole drive (warm start, no switches).

Choices (7 required, 2 optional): yolo11m@device_orin (Orin TRT service :10500), yolo11m / yolo11x / yoloworld @ edge_a6000 (resident servers :10711-13), yolo11m / yolo11x / yoloworld @ cloud (the same A6000 servers, public_cloud delay trace p50/p90 = 121/186 ms, table RTT 186.5 ms), optional gdino_tiny@edge_a6000 (needs a server on :10714) and yolo11n@device_orin (needs the Orin yolo11n_trt service :10501). Qwen (3B/7B, decision or grounding) is excluded: 0.4 to 0.6 s per frame and no per-frame boxes, so it cannot serve as a 10 Hz brake-trigger detector (reason stored in `screen.excluded`).

Tie-breaks, in order: lowest collision rate; highest mean per-episode min TTC (an episode without a TTC value ranks last); lowest mean time-to-brake; lowest mean uplink bytes to remote placements; then (rung, placement) name order. The decision is deterministic given the screen rows; one rep per cell is coarse (collision rate is 0 or 1 per choice), so use `screen.reps: 2` or more if the time allows.

## 2. Scene `conflict_v1`: phase optima conflict

Per-phase scores (`runners/sd/scoring.py`, computed from ticks.csv/events.json, added to every summary row):

| phase | score | better | what it rewards |
|---|---|---|---|
| SURVEIL | `surveil_det_dist_m` (and `surveil_warn_s`) | larger | first served detection of the approaching target (distance along the road at the first positive detection of any vehicle/person class during creep/station) |
| EMERGENCY | `time_to_brake_s` | smaller | trigger time minus the time the obstacle becomes visible (first tick with obstacle gap <= reveal gap) |
| FOLLOW | `follow_gap_rms_m`, `follow_gap_jitter` | smaller | RMS deviation of the true gap from the 15 m set-point and the std of its per-tick change, after 5 s settling |

Scene changes (`SD.yaml scenes.conflict_v1`, `--scene conflict_v1`; the classic scene is untouched and the reveal gap stays a separate parameter):
- FOLLOW: `follow_perception`. The follower acts on the leader position of the last frame whose served detections contain it, aged by the answer latency of that frame (capture to result), and holds it while frames miss the leader. The leader speed is 5 +- 2 m/s (6 s period) so a stale measurement costs gap accuracy. Fast, reliable rungs win.
- EMERGENCY: unchanged mechanism, late reveal (`--reveal-gap`); the low end-to-end latency wins.
- SURVEIL: the oncoming target is a bicycle at 6 m/s (person-like detection range: yolo11m/x r50 30 m, yoloworld 40 m, results/summaries/phantom_brake.md) inside the 83 m station gap, so the long-range rung detects it earlier. Range, not latency, wins.

How the conflict was checked (CPU, `python -m runners.sd.conflict_check`): predicted scores from the profile tables (FOLLOW proxy = predicted end-to-end p90, EMERGENCY = expected time-to-brake of the arbiter rule, SURVEIL = person r50), best choice per phase and network:

| net | choice | e2e p90 ms (FOLLOW proxy) | T_brake ms (EMERGENCY) | person r50 m (SURVEIL) |
|---|---|---|---|---|
| wifi | yolo11m@cloud | 205.7 | 617 | 30 |
| wifi | yolo11m@device_orin | 24.4 | 224 | 30 |
| wifi | yolo11m@edge_a6000 | 43.5 | 244 | 30 |
| wifi | yolo11x@cloud | 210.8 | 632 | 30 |
| wifi | yolo11x@edge_a6000 | 48.7 | 249 | 30 |
| wifi | yoloworld@cloud | 212.3 | 637 | 40 |
| wifi | yoloworld@edge_a6000 | 50.2 | 250 | 40 |
| 5g | yolo11m@cloud | 205.7 | 617 | 30 |
| 5g | yolo11m@device_orin | 24.4 | 224 | 30 |
| 5g | yolo11m@edge_a6000 | 73.2 | 273 | 30 |
| 5g | yolo11x@cloud | 210.8 | 632 | 30 |
| 5g | yolo11x@edge_a6000 | 78.3 | 278 | 30 |
| 5g | yoloworld@cloud | 212.3 | 637 | 40 |
| 5g | yoloworld@edge_a6000 | 79.9 | 280 | 40 |

| net | best FOLLOW | best EMERGENCY | best SURVEIL | conflict (no single choice wins all three) |
|---|---|---|---|---|
| wifi | yolo11m@device_orin | yolo11m@device_orin | yoloworld@edge_a6000 | yes |
| 5g | yolo11m@device_orin | yolo11m@device_orin | yoloworld@edge_a6000 | yes |

So yolo11m on the Orin wins FOLLOW and EMERGENCY (no RTT, lowest latency) and yoloworld on the edge wins SURVEIL (longest range): no single choice wins all three on wifi or 5g (unit test `test_conflict_on_measured_profiles`). This is a prediction from profiles. The measured version is the screen table (per-phase means of the three scores per choice): check it after the screen and adjust the scene constants (`scenes.conflict_v1`) if the live table disagrees (for example if the bicycle is detected at a similar range by all rungs). The kinematic fake env cannot test latency effects, so it only verifies the plumbing.

## 3. Dynamic network (`--nets dynamic`)

Schedule (`SD.yaml network_conditions.dynamic`): wifi from the start, 5g from the moment the ego enters the cruise stage (hazard approach), wifi again when it stops at the obstacle (stage wait). Justification: the degradation starts exactly when EMERGENCY begins, so the edge choice made under wifi in FOLLOW becomes wrong for the phase that needs the lowest time-to-brake, and it recovers before SURVEIL so the return path is exercised too. The edge placement applies the active profile's delay trace per request (`runners/sd/netsched.py`, `NetEmulator`, `TcpBackend.delay_source`); the cloud placement always uses the public_cloud trace; the Orin has no emulated network. The active profile and the applied RTT sample are logged per frame (ticks.csv `net_profile`, `rtt_applied_ms`).

What the arbiter observes (not an oracle): it never sees the schedule. `NetObserver` feeds it (a) the measured RTT of each remote request (reply latency minus the server processing time) and (b) a 1 Hz probe of the link (needed while the policy is on the local Orin), each visible only 0.5 s after it was taken; the estimate is the p50/p90 of the samples of the last 3 s, falling back to the nominal wifi profile when nothing is visible; its profile name is the nearest known profile by p50. The estimate is logged per frame (`rtt_obs_p50`, `rtt_obs_p90`) next to the true one. Fixed policies ignore it; `best_single_static` uses its selection for the `dynamic` condition.

## 4. Per-policy reporting

New summary columns (all additive, from `<episode>/resources.json` and the tegra copy): `uplink_bytes_remote` (framed request bytes sent to edge/cloud placements, infer calls only), `edge_gpu_s` / `cloud_gpu_s` (sum of server-reported per-request processing time, i.e. server busy time of the A6000 for this policy, not GPU kernel time; resident idle servers are not charged), `orin_busy_s`, `lan_bytes_orin`, `orin_energy_j` (integral of the three Orin rails above the 9.61 W idle of results/summaries/orin_idle_power.csv over the episode window, 1 s buckets from `server.tegra`, read-only fetched after the Orin service stops; only for policies that used the Orin), `orin_mean_w`, and the phase scores of section 2. `runners/sd/sweep_report.py <sweep_dir> [--reuse DIR] [--fig out.png]` prints k/n with the Wilson 95% interval per policy x network x reveal gap, min gap / TTC, impact speed, EMERGENCY deadline-miss rate, switch cost, and the extra columns when the data has them; the figure has one panel per network.

## 5. Run commands (screen, pick, sweep)

All from the repo root with `PY=~/miniconda3/envs/claspr-core/bin/python`; live runs hold the A6000 through the scheduler and the Orin lock per episode.

    # 0. smoke test, 1 rep, 6 episodes (conflict_v1, dynamic + wifi, arbiter / always_device / always_edge), ONE command:
    bash runners/sd/smoke_final.sh
    # 1. screen (about 21 episodes with the 7 required choices; add --with-optional once the gdino_tiny / yolo11n services exist):
    $PY -u -m runners.sd.screen --live --scene conflict_v1 --label screen --framing jpeg --trigger time_window_rate --prio 1
    #    -> results/SD/screen_best_single.json (the pick), results/SD/screen_<time>/summary.csv
    # 2. final sweep (6 policies x reveal gaps 45/50/55/60 x wifi/5g/dynamic x 5 reps = 360 episodes), resumable with --resume DIR:
    $PY -u -m runners.sd.run_sweep --live --scene conflict_v1 --label final --framing jpeg --trigger time_window_rate \
        --nets wifi,5g,dynamic --policies arbiter,arbiter_v0,always_edge,always_device,static_phase,best_single_static --reps 5 --prio 1 \
        --stop-at "YYYY-MM-DD HH:MM"
    # 3. report:
    $PY -m runners.sd.sweep_report results/SD/final_<time> --fig results/summaries/sd_final.png > results/summaries/sd_final_table.md

ETA: tonight's realised pace was 1.3 to 1.7 min per episode with the scheduler (about 100 s including the Orin service start/stop and the CARLA reset). Screen 21 x 1.5 = about 0.5 h (about 0.75 h with the optional choices); smoke 6 x 1.7 = about 10 min plus the CARLA start; final sweep 360 x 1.5 min = about 9 h (10 h at 1.7 min); the dynamic condition adds nothing per episode. To fit a shorter window drop reveal gaps or reps (`--gaps 50,60 --reps 3` = 108 episodes = 2.7 h).

Not verified until the smoke test: bicycle spawn and detection ranges in CARLA, the tegra fetch path (`current_run` file on the Orin), the cloud placement port reuse, the gdino_tiny edge server environment, and the real effect of the follow-perception staleness on the FOLLOW score.

## 6. Friday sweep (named preset, one command)

`configs/sd_final_friday.yaml` holds the options (keys = run_sweep flag names; flags on the command line override it):

    PY=~/miniconda3/envs/claspr-core/bin/python
    # screen first (best_single_static needs results/SD/screen_best_single.json), on the same scene as the sweep:
    $PY -u -m runners.sd.screen --live --scene classic --label screen --framing jpeg --trigger time_window_rate --prio 1
    # stage 1, 5 reps (300 episodes):
    $PY -u -m runners.sd.run_sweep --live --preset configs/sd_final_friday.yaml --reps 5 --stop-at "YYYY-MM-DD HH:MM"
    # stage 2: the SAME command with --resume results/SD/friday_<time> --reps 10 adds reps 6 to 10 (rep-major order, finished episodes are skipped)

Design: reveal gaps 48/50/52/55 m x networks wifi/5g/dynamic x policies arbiter_emp, arbiter, always_edge, always_device, best_single_static x 10 reps = 4 x 3 x 5 x 10 = 600 episodes (300 per 5-rep stage). Nothing is reused from earlier batches (`no_reuse`; the earlier sweep used 45/50/55/60 and the 50 m cells were different seeds). Each rep is a seeded shuffle of the 60 cells, so any prefix is balanced.

ETA at the measured pace (SD sweep 1.8 min per episode including the Orin service start/stop, CARLA resets and scheduler waits; the dynamic network adds no per-episode cost, only the lagged observer): 600 x 1.8 = 18 h; stage 1 (300) = 9 h; the 5 reps of stage 2 another 9 h. arbiter_emp, arbiter and always_device take the Orin lock and service per episode (the slowest path); always_edge and best_single_static (if it picks an edge choice) are faster, so 1.6 min per episode is a fair lower bound (16 h). With `--stop-at` the last stage ends cleanly; the report (`sweep_report`) is valid at any prefix.

Recommendation: run stage 1 (5 reps, about 9 h) and read it before committing the second half. At 5 reps per cell the Wilson interval on a 0 to 1 collision rate is about 0.2 wide at best, so only large policy differences are resolvable; 10 reps halve that.

Scene decision (`scene` in the preset; `--scene classic|conflict_v1`): the gap list is defined on the classic reveal-gap scene (leader, static obstacle revealed at the gap, SURVEIL target), where 48 to 55 m is the near-critical range measured tonight (always_edge 0 of 15 collisions at 50 m versus arbiter 50 to 60 percent). conflict_v1 changes the FOLLOW and SURVEIL phase (follow-perception, bicycle target) and is not calibrated to these gaps, nor validated on CARLA (not verified in the smoke). Recommendation: classic for the gap sweep so Friday is comparable with tonight and the arbiter_emp table (an EMERGENCY-only table) is tested where it was designed; run conflict_v1 only as a separate, smaller stage (for example 1 gap x 3 nets x 5 policies x 5 reps = 75 episodes, 2.3 h) if the phase-conflict claim is wanted. The preset selects classic.

arbiter_emp: EMERGENCY from results/summaries/sd_empirical_table.csv (built by `python -m runners.sd.build_empirical` from SB, SB_long and Orin screens, no SD episodes; documented in results/summaries/sd_empirical.md); SURVEIL and FOLLOW as arbiter_v0. At SD speed and 48 to 55 m the stop is barely feasible (t_crit 0 to 0.2 s), so the table's choice there is the lowest-lag rung; the table has no yolo11m@edge cell, so the Orin yolo11m is chosen only when its measured lag wins. Check the first 20 episodes of stage 1 for the chosen choice (arbiter_ticks.csv, `choice_source` = emp) before letting it run unattended.

## 7. oracle and rule_filled (T2 and T3 of the approval tests)

Both are sweep policies (`--policies ...,oracle,rule_filled`, in `configs/sd_final_friday.yaml`; with 7 policies the preset is 4 gaps x 3 nets x 7 x 10 reps = 840 episodes, 420 per 5-rep stage, so drop reps or gaps to fit the window). Both can pick the Orin, so they take the Orin lock and service per episode like `arbiter`.

### oracle (`runners/sd/oracle.py`): upper bound for the T2 regret
Knows what the arbiter cannot: the reveal gap and cruise speed of the episode (from the episode config), and the TRUE network of every phase (wifi / 5g throughout; `dynamic`: wifi in FOLLOW, 5g in EMERGENCY, wifi in SURVEIL, read from `network_conditions.dynamic`; the profile p50/p90, not per-request samples). It prewarms the next phase's model with its own choice and never re-decides inside a phase; it still pays the real switch cost. It does not know detections, jitter or drops.
Picks per phase among the servable candidates: EMERGENCY from the empirical table (`EmpiricalTable.select` at the true network, known gap and speed: highest shrunk P(lag <= t_crit); lowest mean lag when t_crit <= 0, the usual case at 48 to 55 m; profile expected-time-to-brake when no candidate has empirical data); FOLLOW the minimum predicted end-to-end p90; SURVEIL the largest person r50 (the last two are the `conflict_check` optima). Choice source logged as `oracle_emp` / `oracle_profile`.

### rule_filled (`runners/sd/rule_filled.py`): table filled from specs only, for T3
No per-rung measurement of the target tier: inputs are model size (params, GFLOPs), tier nominal compute class, placement link, a nominal RTT class per network (wifi 25, 5g 50, public cloud 150 ms). The profile latencies are never read (unit test corrupts them). Rules: EMERGENCY minimises the expected time to brake (k=2 results plus the wait for a positive frame from a size-class hit-rate prior); FOLLOW the lowest end-to-end estimate among non-nano models; SURVEIL the largest model with e2e within the deadline. `fill_table(...)` prints the explicit table; the policy looks it up by the observed network name (no online estimator, not sticky, choice source `rule_filled`). The size-class q and the transformer factor were set after a first validation pass (the naive latency-only rule chose the nano model in EMERGENCY), so the offline numbers are optimistic; disclose this in the T3 write-up.

Validation on held-out tiers/networks (CPU): `python -m runners.sd.rule_filled --validate [--holdout placement:device_orin|placement:edge_a6000|placement:cloud|net:5g|net:wifi] [--fit] [--out results/summaries/sd_rule_filled_validation.md]` (default: none plus every holdout, with and without utilisation fitted on the other placements). It reports agreement with the profile optimum and with the empirical-table pick, predicted vs observed service latency per rung, and the regret of the rule pick in observed expected time-to-brake.
Tests: `tests/test_sd3_oracle_rule.py`.

## 8. Extra condition schedules: `edge_contention` and `fog` (sd4)

Selected like the dynamic network, as values of `--nets` (`--nets wifi,5g,dynamic,edge_contention,fog`). Code in `runners/sd/conditions.py` (+ `runners/sd/gpu_load.py`), config in `SD.yaml conditions`, tests `tests/test_sd4_conditions.py`. Both run on the wifi profile (`conditions.base_net`), so policies (including `best_single_static`, which reads its wifi pick), resource columns and `sweep_report` work unchanged; the run id is `SD_<policy>_<cond>_g<gap>_rep<n>`. New hooks: `run_loop(..., cond=)`, extra tick columns `cond_active`, `edge_excess_p50_ms`, `edge_excess_p90_ms` (edge_contention) or `fog_density`, `fog_distance` (fog), `<episode>/condition.json` and `run_meta.json["condition"]`, summary columns `cond, load_start_t, load_stop_t, edge_n_pre, edge_n_during, edge_proc_ms_pre, edge_proc_ms_during, edge_proc_rise_ms, fog_start_t, fog_max_density`. Also `run_sweep --port-offset N` (edge server ports + N) so two sweeps can keep resident servers at the same time.

### edge_contention
- Load: `gpu_load.py`, a child process pinned to the A6000 (CUDA_VISIBLE_DEVICES = timed.live.gpu), bursts of fp32 6144x6144 matmuls of seeded random length (0.5 to 1.5 x 40 ms) at 90 percent duty, seed = episode index. It is spawned idle inside the episode's A6000 lock (right after the CARLA reset), gets `go` when the ego enters stage `cruise` (hazard approach, the start of EMERGENCY) and `stop` at stage `wait`, so contention covers the emergency stretch only. Start/stop times (sim time, stage, wall clock) are in `condition.json`, the child's own log is `<episode>/gpu_load.jsonl`.
- Lifetime: the child is closed (stop, quit, terminate, kill) in a `finally` inside the lock block, so it is dead before the lock is released; it also exits on stdin EOF and when its parent dies (getppid poll). It never runs outside a held A6000 lock, and does not touch other runs.
- Observation: the arbiter is not told the schedule. `EdgeLatencyObserver` takes, for every reply from a remote placement, server_processing_time minus the nominal latency of that rung (profile table lat_p50), visible after 0.5 s, p50/p90 over 3 s, held 10 s when no edge request is made, and adds it to the network state's RTT p50/p90 (so the table's predicted latency of every remote choice rises, and policies that compare predictions can move to the Orin). No probe: the A6000 servers accept one client at a time, so the arbiter only learns about contention by using the edge. Fixed policies and arbiter_emp (empirical table) ignore the estimate and just feel the slower replies.
- Logged evidence: `edge_proc_ms_pre / during / rise` (mean server processing time of remote replies before and while the load is on), per-tick `edge_excess_*`.

### fog
- CARLA `fog_density` ramps linearly 0 to 60 over 4 s starting at stage `cruise`, then holds (`fog_distance` 0, `fog_falloff` 0.2); other weather untouched. The weather is set only when the density moved by 0.5 or more. Per-tick `fog_density` in ticks.csv, per-stage weather at stage entry and the max in `condition.json`/`run_meta.json`.
- The arbiter sees nothing: fog only changes the detector's output (hit rate, trigger time), as in the real world. Fake env: detection ranges scale by `Fog.visibility()` (stand-in only).

Preset: `configs/sd_final_friday_cond.yaml` (label `friday_cond`) is the Friday design restricted to the two new schedules: 2 nets x 4 gaps x 5 policies = 40 cells per rep (200 episodes at 5 reps, about 5 h at 1.6 min). Run it after (or instead of part of) the main preset: `run_sweep --live --preset configs/sd_final_friday_cond.yaml --reps 5 --stop-at ...`. The main preset is unchanged (600 episodes).

## 7. Smoke result (2026-12-16, CARLA 2600, scheduler prio 1)

8 episodes (conflict_v1, 50 m, dynamic and wifi; arbiter, arbiter_emp, always_device, always_edge) and the 15-episode Friday preset run (classic scene, 50 m, 1 rep, 5 policies x wifi/5g/dynamic) completed with no failed episode. Fixed on the way: the gdino_tiny edge server needs the claspr-vlm environment (transformers; `screen.infra.live.python`); the extra-infra Orin `yolo11n` service (port 10501) is not provisioned, so it is not offered (arbiter policies had picked it and the connection was refused); the early-exit path of the edge server start-up now terminates the healthy servers instead of leaving them holding their ports; the Orin energy columns are added after the tegra copy arrives (they were silently empty) and the summary header takes the union of all episodes' columns; `--screen-reps N` sets the screen's reps per choice x network. Orin service start varied from 8 s to 347 s when another job held the Orin.
