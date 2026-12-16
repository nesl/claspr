# Plan snapshot at the previous report (2026-12-15 night, before the 12-16 report)
Last decision ID before this report: D-023

| Block | Content | Status |
|---|---|---|
| E0 | Ch3 reproduction headless (A rebuilt, B validated, C v2) | done |
| E1 | Profiling: A6000, Orin | done |
| E1 | Profiling: Thor | kit ready (deploy/thor, never run on a Thor); needs access (Dec 16) |
| E1 | Profiling: H100 | kit ready (deploy/h100/run_all.sh, never run); needs rental |
| E2 | Class A: cloud/edge/device(Orin) | done (device YOLO11m and YOLO11n, 5 reps); add Thor/H100 |
| E2 | Class B DNN screen + SB_long + FM rungs (dnn_era, rate-aware) | done; rate5 running overnight (paper-core cells first) |
| E2 | Class B Qwen7B decision (60 runs) | done (to summarise in morning report) |
| E2 | Class C v3 real Orin (72 runs) + dropout sweep | done |
| E2 | SC_stress (45 runs) | done (to summarise in morning report) |
| E3 | VLM efficiency ablation (size, short constrained outputs, image tokens, AWQ) | Orin blocks running; A6000 cells next |
| E3 | VLA SimLingo in SB/SC (all tiers) | implemented; first SB edge smoke cell ran (metrics under check); full matrix queued |
| E4 | WAM Epona open-loop delay test vs SimLingo | Epona installed, latency measured, delay test done (one scene); SimLingo contrast not done |
| E5 | Arbiter v0 sweep (176 eps) | done: always_edge best; arbiter does not win |
| E5 | Arbiter v1: empirical decision table, best_single_static, condition-schedule episodes, oracle + rule-filled variants | partly built: empirical table + arbiter_emp, best_single_static, dynamic network, Friday preset (sd2); oracle, rule-filled, fog/edge-contention schedules not built; final sweep Dec 18 night |
| E6 | Alpamayo/AlpaSim | optional, H100 only |
| E7 | Frontier VLMs (API) in short-output harness | optional, Dec 19 |
| E8 | Go2 real world: following + stop event, onboard Thor vs remote, route through WiFi coverage drop, 4 policies x 10 trials | real-time bring-up early Jan; trials Jan 5-16 |
