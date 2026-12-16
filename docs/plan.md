# CLASPR plan (Control-Loop-Aware Switching and Placement for Robots)
Target: IROS 2027 (deadline Mar 1, 2027), and closing chapter of the thesis (defense ~Feb 20; experiments freeze Dec 20; advisor review Jan 4).
Upkeep: status column updated in every morning/evening report; scope changes are recorded in docs/decision_log.md first.

## Claims / contributions
C1 Taxonomy: loop structure decides what drives task performance. Class A (open-loop observation): accuracy/range; Class B (one-shot action): reliability-at-range vs time-to-trigger, tail latency at high speed; Class C (closed loop): loop latency and detection-gap length. Measured across DNN -> open-vocab detectors -> VLM -> VLA -> WAM, three tiers (device Orin/Thor, edge A6000, cloud H100), real network traces.
C2 Predictive rule: per-class budget + measured accuracy-vs-distance + latency profile predicts the task-optimal (rung, tier); validated on held-out tiers/models (Thor, H100).
C3 Loop-phase-aware arbiter: switches rung and tier as the task changes phase and conditions change (network, edge contention, visibility, thermal); explainable decision table; warm standby. Must beat best_single_static; evaluated as oracle vs arbiter vs rule-filled table; CARLA + real Go2.

## Experiment blocks (status as of Dec 15 night, updated 22:xx)
| Block | Content | Status |
|---|---|---|
| E0 | Ch3 reproduction headless (A rebuilt, B validated, C v2) | done |
| E1 | Profiling: A6000, Orin | done |
| E1 | Profiling: Thor | kit ready (deploy/thor, never run on a Thor); needs access (Dec 16) |
| E1 | Profiling: H100 | kit ready (deploy/h100/run_all.sh, never run); needs rental |
| E2 | Class A: cloud/edge/device(Orin) | done (device YOLO11m and YOLO11n, 5 reps); add Thor/H100 |
| E2 | Class B DNN screen + SB_long + FM rungs (dnn_era, rate-aware) | done (rate5 120/120, n=5 per cell) |
| E2 | Class B Qwen7B decision (60 runs) | done (60/60, summarised in morning report) |
| E2 | Class C v3 real Orin (72 runs) + dropout sweep | done |
| E2 | SC_stress (45 runs) | done (45/45, summarised in morning report) |
| E3 | VLM efficiency ablation (size, short constrained outputs, image tokens, AWQ) | Orin done (~75 cells); A6000 20/63 cells, 43 left; 3 variants proposed, need user choice |
| E3 | VLA SimLingo in SB/SC (all tiers) | done: 78 matrix runs + 9 own-drive runs, 0 failed; edge only usable tier; 5g own-drive not run |
| E4 | WAM Epona open-loop delay test vs SimLingo | unchanged: Epona latency + delay test done (one scene, no support for delay tolerance); SimLingo contrast not done |
| E5 | Arbiter v0 sweep (176 eps) | done: always_edge best; arbiter does not win |
| E5 | Arbiter v1: empirical decision table, best_single_static, condition-schedule episodes, oracle + rule-filled variants | partly built: empirical table + arbiter_emp, best_single_static, dynamic network, Friday preset (sd2); oracle, rule-filled, fog/edge-contention schedules not built; final sweep Dec 18 night |
| E6 | Alpamayo/AlpaSim | optional, H100 only |
| E7 | Frontier VLMs (API) in short-output harness | optional, Dec 19 |
| E8 | Go2 real world: following + stop event, onboard Thor vs remote, route through WiFi coverage drop, 4 policies x 10 trials | real-time bring-up early Jan; trials Jan 5-16 |

## Schedule
- Wed Dec 16: review overnight; Thor bring-up + overnight profiling; H100 if available; build E5 v1 (empirical table, best_single_static, condition schedule: network degrade, edge contention, fog); VLA timed cells; VLM ablation on A6000.
- Thu Dec 17: Thor/H100 cells into A/B/C; VLM winners live; SCOPE FREEZE (no new experiment types after today).
- Fri Dec 18: fit rule, validate on held-out tiers; rebuild decision table from all tiers; FINAL arbiter sweep overnight (gaps 48/50/52/55, 10 reps, wifi/5g/dynamic; policies: arbiter_emp, arbiter, oracle, rule-filled, best_single_static, always_edge, always_device).
- Sat Dec 19: fill gaps to 5 reps for paper cells; WAM delay test; E7 if time.
- Sun Dec 20: freeze; final tables/figures; results/README.md index.
- Dec 21-Jan 3: light; Go2 real-time bring-up; paper skeleton + thesis chapter outline.
- Jan 4: advisor review (taxonomy tables, rule validation, arbiter result).
- Jan 5-16: Go2 trials; paper draft v1. Jan 20-Feb 10: thesis chapter + IROS draft. Feb 10-20: defense prep, advisor reviews draft. Feb 21-Mar 1: polish, video, submit.

## Risks and cut order
Risks: arbiter not beating best_single_static; Thor JetPack/vLLM issues; H100 kit untested; Go2 real-time; A6000 queue throughput.
Cut order: E7 -> E6 -> WAM closed loop (keep open-loop) -> extra SB grid -> Go2 second task. Never cut: C1 tables, rule validation, arbiter vs best_single_static.

## Positioning (cite and differentiate)
Multi-resolution E2E (ICCPS 2026, CARLA): runtime selection within one model/one tier -> ours: model class x tier x network, loop-phase driven. Offload or Overload (MSR 2026): measurement across onboard/edge/cloud for manipulation -> ours: loop-structure taxonomy + rule + runtime policy, driving + quadruped. RAMS: single-device model switching. ANEC (IROS 2023): latency-aware adaptive driving controller.
