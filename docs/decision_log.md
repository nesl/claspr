# CLASPR decision log (working log)

Format follows the COVEX repo (nesl/fm-switching: research/DECISIONS.md, research/policy_design_log.md). Settled decisions that are final unless explicitly reopened live in `docs/DECISIONS.md`.

Row rules: the lead (flash) may add rows only as PROPOSED, H, M or Q. Only the user moves a row to active. Every new PROPOSED row is reported at the top of the next report. A wrong conclusion is never edited silently: the row is marked WITHDRAWN (with the reason) and, if it was settled, a WITHDRAWN entry goes into `docs/DECISIONS.md`.

## 1. Standing rules (apply to every run, prompt, evaluation)

1. Async world by design: sensors and actuators run on their own clocks; results are never re-timed to a synchronous world (Class C uses the thread-ticked world of D-006 only for the control loop).
2. One network mechanism: NetWaggle delay line with COVEX traces (wifi raw, 5g normalized, public_cloud = 5g raw), seeded start index, applied delay logged in every run.
3. Timed runs are exclusive on the A6000 (scheduler `runners/a6000_sched.py`); functional dry runs may share.
4. Every result is traceable to a commit plus its `run_meta` (and the tier/trigger/framing it records).
5. Ch3 numbers are never cited unless rerun in CLASPR.

## 2. Decisions

| # | date | decision | notes |
|---|---|---|---|
| D-001 | 2026-12-13 | Project = CLASPR (Control-Loop-Aware Switching and Placement for Robots); GearShift as the explanatory metaphor. | User decision 2026-12-13. Name clashes checked (CLASP taken at CoRL et al.). |
| D-002 | 2026-12-13 | Venue = IROS 2027 (Mar 1) instead of RA-L. | User decision 2026-12-13. Recognizable venue for the thesis; deadline after defense. No rebuttal, so the paper must be complete at submission. Settled: DECISIONS.md. |
| D-003 | 2026-12-13 | Scope = extend the open-loop/closed-loop taxonomy (Classes A/B/C) to DNN -> VLM -> VLA -> WAM; no latency-hiding mechanisms. | User decision 2026-12-13 (Mani, Dec 12). Settled: DECISIONS.md. |
| D-004 | 2026-12-13 | Lean CLASPR runner on CARLA 0.9.15 for all classes; 0.9.10.1 Pylot originals kept as reference. | User decision 2026-12-13. Class B cross-check: cloud-device first-detection +14.1 m vs original +14.4 m (results/summaries). |
| D-005 | 2026-12-13 | Network: one mechanism, NetWaggle delay line with COVEX-source traces: wifi (raw), 5g (normalized), public_cloud (5g raw); seeded start index; applied delay logged. | User decision 2026-12-13. Now standing rule 2. Evidence: runners (delay line), run_meta. |
| D-006 | 2026-12-13 | Timing: async world for A/B; thread-ticked sync world for C; real-time check sim/wall 0.95-1.05. | User decision 2026-12-13. Refines standing rule 1. Evidence: run_meta. |
| D-007 | 2026-12-13 | Send policy latest_only (default), fifo_all for Ch3 parity; camera 10 fps; JPEG q90 framing (zlib only for parity). | User decision 2026-12-13. Evidence: runners/framing.py. Early FM/SB_long runs used pickle framing (see morning report anomalies). |
| D-008 | 2026-12-14 | Trigger default time_window_rate (k=2, W = max(0.5 s, 1.2*(k-1)*p90 interval)); fixed W=0.5 s kept as named condition dnn_era. | User decision 2026-12-14. GDINO tiny 3/3 collisions -> 0/3 (orin_fm_rate.md). Settled: DECISIONS.md. |
| D-009 | 2026-12-14 | Phantom-brake metric (rule A: firing frames without GT match; rule B adds beyond-range) for all rungs. | User decision 2026-12-14. Evidence: analysis/phantom.py. Rule A under rate-aware needs a check (morning report 2026-12-16, trigger section). |
| D-010 | 2026-12-14 | Class A rebuilt (Ch3 prototype non-functional); static roadside camera, target approaches at 10 m/s from >=120 m; depth method primary, road-mesh ground plane second estimator. | User decision 2026-12-14. Evidence: results/summaries/class_a_results.md. |
| D-011 | 2026-12-14 | Class C v2/v3: constant-time-headway gap controller + integral (anti-windup) + coast-with-prediction fallback; leader speed profile; 960 Orin engine canonical, 640 runs in appendix_orin640. | User decision 2026-12-14. Dropout bursts longer than the controller hold stall the Ch3 controller. Evidence: appendix_orin640/, class_c_v2_results.md. Which version is canonical for the paper: see Q5 in the 2026-12-16 morning report. |
| D-012 | 2026-12-14 | Device tier = real Orin (TensorRT engines built per device); Ch3 72 ms padding retired; Thor added from Mani's unit; DGX Spark not needed. | User decision 2026-12-14. Settled: DECISIONS.md. Evidence: results/summaries/orin_*.md. |
| D-013 | 2026-12-14 | Tiers: device Orin/Thor, edge A6000, cloud H100 (A6000 + traces as stand-in until rental, labelled). | User decision 2026-12-14. Conditional on Q4. Evidence: configs/tiers.yaml. |
| D-014 | 2026-12-14 | Model ladder: YOLO11 n/m/x; YOLO-World, GDINO tiny/base, DETR; Qwen2.5-VL 3B (device) / 7B (edge/cloud) decision; SimLingo action-only optimized build (merge + sdpa + compile), commentary as CoT ablation; Epona as open-loop WAM; Alpamayo/AlpaSim optional on H100. | User decision 2026-12-14. Alpamayo/AlpaSim: P2. |
| D-015 | 2026-12-15 | FM output policy: short constrained outputs (guided decoding + per-mode max_tokens): yes/no, gap number, {brake,hold,accelerate}; full grounding only as offline long-output reference. | User decision 2026-12-15. Evidence pending: M9 (VLM ablation; Orin numbers say numeric distance and one-word actions are unusable, which needs the user's call). |
| D-016 | 2026-12-15 | Arbiter v0 result: always_edge (yolo11x@edge) beats both arbiter variants in the reveal sweep; deadline clipping forced yolo11m@Orin. Next: empirical decision table (measured time-to-trigger), best_single_static, condition-changing scenarios. | User decision 2026-12-15 (sweep read). Evidence: results/summaries/sd_report.md. The empirical table choice of statistic is D-028 (PROPOSED). |
| D-017 | 2026-12-15 | Evaluation framing against "it's a lookup table": oracle vs arbiter (online estimation, anticipation, transitions) vs rule-filled table (held-out validation). | User decision 2026-12-15. Tests T2 and T3; oracle and rule-filled are not built (Q1). |
| D-018 | 2026-12-15 | Stateful/KV-cache switching kept minimal (one state-migration-cost measurement); full treatment belongs to COVEX. | User decision 2026-12-15. See P3. |
| D-019 | 2026-12-15 | Ch3 errata kept internal (docs/internal/ch3_errata.md); thesis uses CLASPR reruns for untraceable Ch3 numbers. | User decision 2026-12-15. Now standing rule 5. |
| D-020 | 2026-12-15 | Go2 real-world: following + stop event, onboard Thor vs remote, route through a WiFi coverage drop; real-time bring-up in early January. | User decision 2026-12-15. See P1. |
| D-021 | 2026-12-15 | Freeze experiments Dec 20; Jan 4 Mani review. | User decision 2026-12-15. Settled: DECISIONS.md. Evidence: docs/plan.md. |
| D-022 | 2026-12-15 | A6000 discipline: timed runs exclusive via priority scheduler (SD > SC > Qwen > rest); functional dry runs may share. | User decision 2026-12-15. Now standing rule 3. Refined by D-024. Evidence: runners/a6000_sched.py (939fa8c). |
| D-023 | 2026-12-15 | Repo workflow: single branch main, <=35-char messages, no attribution, tests before push, hourly push while runs are active. | User decision 2026-12-15. Evidence: docs/internal/agent_rules_night2.md. |
| D-024 | 2026-12-15 | A6000 order after Qwen7B: 4 Epona, 5 VLA SimLingo (SB first, then SC_stress), 6 rate5 (paper-core cells first: 40 mph car, 20 mph person, all tiers), 7 VLM A6000 cells and everything else; enforced by the scheduler, not first come first served. | User decision 2026-12-15 (approved night plan, item 1). Refines D-022. Evidence: a286ea7, 913484c. |
| D-025 | 2026-12-15 | Epona GPU blocks run on the A6000 through the scheduler (priority 4), not on the 3090 Ti. | PROPOSED by flash, awaiting user. Deviates from the instruction to use the 3090 Ti when CARLA is idle: the SD sweep held CARLA on the 3090 Ti all night. The blocks already ran (under 2 min each). See Q3. Evidence: results/summaries/wam_report.md. |
| D-026 | 2026-12-15 | rate5 driver restarted on the updated priorities (it had been queued at priority 4 ahead of the VLA matrix from old worktree code). | Operational, made by flash; kept by user 2026-12-16. Runs are resumable, no result was lost. Evidence: sb worktree rebase onto main. |
| D-027 | 2026-12-15 | Disk: all new weights/envs on /mnt/ssd; frames saved only for rep 1 of each new cell; free disk reported at each hourly push. Hourly push is gated on the test suite. | User decision 2026-12-15 (disk part, night plan item 2); test gate by flash after a red push at 20:16 (fixed in b7aee63). Floor 40 GB on /. Evidence: overnight_log.md. |
| D-028 | 2026-12-16 | arbiter_emp ranks EMERGENCY choices by trigger lag (shrunk P(lag <= critical time)), not by expected trigger distance, with no deadline gating. Table built from SB/SB_long/Orin screens only (no SD episodes). | PROPOSED by flash, awaiting user. Deviates from "max expected trigger distance": the distance statistic saturates for the YOLO rungs at the SD reveal ranges (84-100 m vs obstacle at 45-60 m). Current runs may continue. See Q2, T4. Evidence: results/summaries/sd_empirical.md, runners/sd/empirical.py. |
| D-030 | 2026-12-16 | Friday sweep preset (configs/sd_final_friday.yaml): classic scene, gaps 48/50/52/55, wifi/5g/dynamic, 5-rep first stage then 10; conflict_v1 only as a separate 75-episode stage; best_single_static screen must run first. | Gaps and policies per the user's sweep-read instruction 2026-12-15; staging (5 reps first, conflict_v1 separate) by flash. Conditional on Q1 (oracle and rule-filled are not in the preset). About 600 episodes, about 18 h. Evidence: docs/sd_final_sweep.md. |
| D-032 | 2026-12-16 | VLA (SimLingo) client re-expresses each plan in the current ego frame by default (plan compensation); raw-stale runs kept as an ablation; plan age at actuation logged before compensation. A straight-road SB variant and an own-cruise-speed start were added. | PROPOSED by flash, awaiting user (row added without approval). Reason: stale plans (90-120 ms) made steering oscillate; the Town05 SB route stops at a T-junction 85-153 m before the obstacle. Compensation did not help at 60 mph in a 1-vs-3 comparison. Evidence: results/summaries/vla_report.md. |
| D-033 | 2026-12-16 | VLA matrix extended with an own-drive clean hand-over variant on SB_long (SimLingo drives from rest at its own speed, no forced speed; edge, cloud wifi, Orin; 3 reps; 5g not run). | PROPOSED by flash, awaiting user (row added without approval). Refines D-032: the forced 17.9/26.8 m/s hand-over confounded most cells. Evidence: results/summaries/vla_report.md, vla_table.md. |
| D-034 | 2026-12-16 | VLM ablation A6000 tier started at 05:45 (priority 7) after the A6000 was found idle since about 01:16; stopped at 06:30 with 20 of 63 cells done; remaining 43 resume with analysis/vlm_ablation/run_a6000.sh. | PROPOSED by flash, awaiting user (row added without approval). The Friday sweep will need the GPU, so the rest waits. Evidence: results/summaries/vlm_ablation.md, overnight_log.md. |
| D-035 | 2026-12-16 | analysis/phantom.py: take the person GT box from configs/obstacle_bbox.json (centre z 0.93) by default, ignoring a logged walker box with bb_loc (0,0,0); then regenerate sb_paper_cells, phantom_brake and the Orin/SB_long phantom columns. The trigger is NOT changed. | PROPOSED by flash, awaiting user (from the ph agent). Reason: rate-run logs give the walker origin at the feet, so the GT box is 0.93 m too low and correct detections get IoU 0.13-0.18 (< 0.3). Until then person phantom numbers from runs that log the obstacle are overstated. The option `bbox="config"` exists; defaults unchanged. Evidence: results/summaries/phantom_rate5.md (branch w-ph). |
| D-036 | 2026-12-16 | SD conditions `edge_contention` and `fog` are `--nets` values on the wifi base profile. edge_contention: seeded A6000 fp32 matmul load (6144x6144 bursts, 90% duty) from stage cruise to stage wait, spawned and killed inside the episode's A6000 lock; the arbiter sees it only through the lagged observed edge excess (server time minus profile lat_p50, added to RTT). fog: fog_density 0 to 60 over 4 s from stage cruise, invisible to the arbiter. | PROPOSED by flash, awaiting user (from the sd4 agent). Closes the missing-conditions part of Q1. Evidence: docs/sd_final_sweep.md section 7, branch w-sd4. |
| D-037 | 2026-12-16 | The two new conditions run as a separate add-on preset configs/sd_final_friday_cond.yaml (label friday_cond, 40 cells per rep, 200 episodes at 5 reps), not inside configs/sd_final_friday.yaml. | PROPOSED by flash, awaiting user (from the sd4 agent). Putting them in the main preset would grow it from 600 to 1000 episodes. Conditional on Q5, Q6. |

D-029 moved to H1; D-031 moved to M7 (numbers kept, no row deleted silently).

## 3. Hypotheses (expected behaviour, tested, never designed toward)

| # | date | hypothesis | status and evidence |
|---|---|---|---|
| H1 | 2026-12-16 (was D-029) | The served-frame interval, not the per-frame hit rate, explains the always_edge advantage over the arbiter's yolo11m@Orin choice. | Partly supported. First-frame hit rate 0.54 (55/102) for yolo11m@Orin vs 0.68 (26/38) for yolo11x@edge, Fisher p = 0.13 (not significant); served-frame interval 0.156 s vs 0.115 s under the k=2 trigger explains most of the lag gap. Test uses SD tick logs (hit flag), not IoU; the sweep saved no per-frame detections. Evidence: results/summaries/sd_hitrate.md. |
| H2 | 2026-12-16 | The arbiter beats best_single_static only under condition-changing scenarios (phase optima conflict, dynamic network); under a fixed condition a single static choice is as good. | Untested. Tested by T1 on the Friday sweep (classic gaps vs conflict_v1 and the dynamic network). Tonight's 176 episodes had no dynamic condition and no best_single_static policy. |
| H3 | 2026-12-16 | The device-vs-cloud latency gap is larger for foundation models (3 to 4x) than for DNNs (1.4 to 1.7x) on TensorRT. | Untested as stated. Partial numbers from existing runs: server p50 edge vs Orin GDINO tiny 180 vs 697 ms (3.9x), YOLO-World 32 vs 75 ms (2.3x), Qwen 3B decision 160 ms (A6000) vs about 510 ms (Orin) (about 3.2x); the DNN ratio is not computed (class_a e2e 18.5 ms edge vs 40.8 ms device is not like-for-like). Evidence: orin_fm_sb.csv, vlm_ablation.csv. Needs M5 and the H100/Thor rows. |

## 4. Approval tests (pre-registered BEFORE the Friday sweep)

Criteria below are fixed from the 2026-12-16 instruction and the metrics the sweep already logs; wording of the pass rules is drafted by flash and awaits the user's confirmation before the sweep starts. Data is marked SPENT once used. Tonight's 176-episode sweep is exploratory and already spent for design (H1 used its tick logs); it is not usable for T1 to T4.

| # | test | criteria (fixed now) | data status |
|---|---|---|---|
| T1 | arbiter vs best_single_static | Per network (wifi, 5g, dynamic) and gap: collision rate with Wilson 95% intervals, and stop distance (mean, bootstrap 95% CI) from the Friday sweep. Pass if the arbiter's collision rate is not worse and its interval separates or its stop distance is longer with CI excluding zero, on the conflict_v1 and dynamic cells (H2); no claim on classic fixed cells. | UNSPENT. best_single_static selected by `runners.sd.screen` on SB/SB_long screens only. |
| T2 | arbiter vs oracle (regret) | Regret per episode = outcome(oracle choice) minus outcome(arbiter), for collisions and stop distance; report mean regret with 95% CI per cell; the oracle is the best fixed choice per phase and condition from the sweep. | UNSPENT. Oracle policy not built (Q1). |
| T3 | arbiter vs rule-filled table on held-out tiers/conditions | Fill the table by rule (no measurement) for tiers/conditions held out of the empirical table (Thor, H100/cloud, dynamic network if available); compare collisions and stop distance with the same CIs. | UNSPENT. Rule-filled policy not built (Q1); held-out tiers depend on Thor/H100 (Q4). |
| T4 | decision table built on SB/SB_long screens predicts SD outcomes | Rank agreement: the choice ranked best by arbiter_emp per phase and condition should have the lowest observed collision rate and shortest time-to-brake in the Friday sweep. If not, record why (statistic, saturation, framing, per-frame hit rate). | UNSPENT. Table built from 127 SB/SB_long/Orin-screen car runs, no SD episodes (D-028 PROPOSED). |

## 5. Measurements (DONE with key numbers, or PENDING)

| # | date | measurement | status and key numbers |
|---|---|---|---|
| M1 | 2026-12-16 | Class A baselines (5 reps) | DONE. First detection cloud 57.1, edge 53.9, device YOLO11m 44.8, YOLO11n 36.9 m; depth speed MAE 0.21, 0.31, 0.66, 0.88 m/s. e2e not like-for-like. results/summaries/class_a_results.md |
| M2 | 2026-12-16 | Class B baselines (SB, rate5 n=5, dnn_era n=3) | DONE. No collisions in A6000 paper cells with either trigger; YOLO-World brakes 135 to 145 m (cars), 35 to 47 m (persons); Qwen 7B decision brakes 5/5 for cars, 0/5 for persons; Orin GDINO tiny and Qwen 3B with fixed W collide 3/3. Rate-aware vs dnn_era confounded by framing and n. morning_report_2026-12-16.md |
| M3 | 2026-12-16 | Class C: controller v3 vs v4; SC_stress (45 runs) | DONE. v4 gap RMS 3.6 vs 4.0 m (dd), 5 m/s offset 3.6 to 2.2 m, 10 m/s offset not removed; SC_stress gap RMS 3.3 to 6.4 m, no collisions, min gap about 17 m, n=3. |
| M4 | 2026-12-16 | FM detector ranges and FP/frame | Ranges DONE: YOLO11x 135.7 m, YOLO-World 146.7 m (SB_long), GDINO tiny/base censored at 400 m. FP per frame PENDING (only phantom rate per run exists: GDINO tiny person 18/24 rule A before rate5; per-frame FP not computed). |
| M5 | 2026-12-16 | Orin TRT gaps | PARTIAL. yolo11m TRT 11.7 ms total p50 vs 28.0 ms PyTorch fp32 on the Orin; yolo11n TRT 7.9 ms; Orin idle 9.6 W, yolo11m_trt 7.8 W above idle. Edge-vs-device TRT ratio per rung not computed (see H3). results/summaries/orin_profiling.csv |
| M6 | 2026-12-16 | Switch cost | DONE. 2 ms per switch with warm standby (arbiter: 2 switches = 4 ms); 2.6 to 3.5 s cold (static_phase). SD sweep. |
| M7 | 2026-12-16 (was D-031) | Epona delay test | DONE (one scene, five correlated sequences). No support for "the world model tolerates delay better": paired FDE@1s +0.53 m (100 ms) to +5.71 m (1000 ms) vs +0.08 to +0.52 m for a constant-velocity baseline; Epona underestimates ego speed by about 40% (FDE@3s 15.7 m vs 3.05 m); planning latency 286 ms (streaming) to 911 ms. SimLingo contrast not done (no open-loop call, camera mismatch). results/summaries/wam_report.md |
| M8 | 2026-12-16 | VLA SimLingo latency and behaviour | DONE, n=3. Server 46-48 ms (A6000), 180 ms (Orin); plan age p50 edge 100-120, cloud wifi 130-150, 5g 150-190, Orin 290-315 ms. First brake 4 to 22 m before the obstacle (median 7 m); Orin cannot hold the lane. 5g own-drive not run. results/summaries/vla_report.md |
| M9 | 2026-12-16 | VLM efficiency ablation | PENDING. Orin tier done (about 75 cells); A6000 20 of 63 cells, 43 left. Three variants proposed in vlm_ablation.md await the user. |
| M10 | - | H100 profiling | PENDING. Kit ready (deploy/h100), never run; needs rental. |
| M11 | - | Thor profiling | PENDING. Kit ready (deploy/thor), never run; needs access. |
| M12 | 2026-12-16 | Rate5 person phantom re-label (hand labels on rep-1 saved frames) | DONE. YOLO-World: 6/6 rate runs are true detections (hand label); rule A with the logged box flags 6/6, with the config box 0/6; all runs 30/30 -> 1/30 (dnn_era 3/18 unchanged). GDINO tiny: 2 true, 4 false positives of 6 (sidewalk, building fronts); all runs 30/30 -> 18/30 (dnn_era 12/18 unchanged). The rate-aware trigger did not create the false positives. Weak points: 12 firing frames are never saved (judged from the preceding frame and logged box); the corrected GT box is taller than the YOLO-World box (IoU 0.44-0.52). results/summaries/phantom_rate5.md |
| M13 | 2026-12-16 | SD edge_contention and fog smoke (1 episode per cell, gap 50 m, CARLA) | DONE, single episodes (not evidence of an effect). Load raised yolo11x edge server time 16.9 to 36.2 ms (+19.3 ms, 2.1x); arbiter switched to yolo11m@Orin at EMERGENCY and collided slightly (min gap -0.12 m); always_edge also collided at 0.10 m/s. Fog 60 delayed the always_edge trigger to a 37.3 m gap (impact 2.0 m/s; hits at 40-49 m 0/3 vs 3/4 clear) and the arbiter's Orin yolo11m to 22.4 m (collided). Clear baseline always_edge: no collision, min gap 1.4 m, trigger at 42.6 m. Observer bias about 6 ms in clear FOLLOW. results/SD/sd4smoke_* (untracked), branch w-sd4 |

## 6. Open questions (Q#; later "RESOLVED by D-0xx")

| # | question |
|---|---|
| Q1 | Oracle and rule-filled policies are missing from the Friday preset (needed for T2 and T3). Who builds them and by when (scope freeze Thu Dec 17)? |
| Q2 | Does D-028 stand (rank EMERGENCY choices by trigger lag, no deadline gating) or should the arbiter rank by expected trigger distance as instructed? |
| Q3 | Does D-025 stand (Epona blocks on the A6000 instead of the 3090 Ti)? The blocks already ran. |
| Q4 | The cloud tier stays an A6000 plus traces stand-in if there is no H100 by Dec 18. Confirm. |
| Q5 | Is the edge_contention load strong enough (about 2.1x, yolo11x edge still about 50 ms)? Raise duty, burst length or size in SD.yaml? |
| Q6 | Fog density: 60 (already delays the trigger about 5 m for yolo11x and about 20 m for the Orin yolo11m at a 50 m gap) or a milder 30 to 40? Decide after the stage-1 results. |

## 7. Pinned (P#, with why pinned)

| # | item | why pinned |
|---|---|---|
| P1 | Go2 real-time (after sim, early Jan) | Needs the sim results and Thor bring-up first; trials Jan 5-16 (D-020). |
| P2 | Alpamayo/AlpaSim | Optional, H100 only; no H100 access. |
| P3 | Stateful/KV switching beyond one measurement | COVEX scope (D-018). |
| P4 | Thermal condition schedule | Not needed for the frozen experiment set; revisit only if Thor/Orin throttling shows up in the sweeps. |
