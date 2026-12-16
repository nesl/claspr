# Plan snapshot at the previous report (plan as seeded by the user, Dec 15 night, before the lead's status edits)
Last decision ID before this report: D-023

| Block | Content | Status |
|---|---|---|
| E0 | Ch3 reproduction headless (A rebuilt, B validated, C v2) | done |
| E1 | Profiling: A6000, Orin | done |
| E1 | Profiling: Thor | kit ready; needs access (Dec 16) |
| E1 | Profiling: H100 | kit ready; needs rental |
| E2 | Class A: cloud/edge/device(Orin) | done; add Thor/H100 |
| E2 | Class B DNN screen + SB_long + FM rungs (dnn_era, rate-aware) | done / rate5 partial overnight |
| E2 | Class B Qwen7B decision (60 runs) | done (to summarise) |
| E2 | Class C v3 real Orin (72 runs) + dropout sweep | done |
| E2 | SC_stress (45 runs) | done (to summarise) |
| E3 | VLM efficiency ablation (size, short constrained outputs, image tokens, AWQ) | Orin running; A6000 next |
| E3 | VLA SimLingo in SB/SC (all tiers) | integration in progress |
| E4 | WAM Epona open-loop delay test vs SimLingo | install in progress |
| E5 | Arbiter v0 sweep (176 eps) | done: always_edge best; arbiter does not win |
| E5 | Arbiter v1: empirical decision table, best_single_static, condition-schedule episodes, oracle + rule-filled variants | to build Dec 16-17; final sweep Dec 18 night |
| E6 | Alpamayo/AlpaSim | optional, H100 only |
| E7 | Frontier VLMs (API) in short-output harness | optional, Dec 19 |
| E8 | Go2 real world: following + stop event, onboard Thor vs remote, route through WiFi coverage drop, 4 policies x 10 trials | real-time bring-up early Jan; trials Jan 5-16 |
