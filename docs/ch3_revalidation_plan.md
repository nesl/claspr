# Ch3 re-validation: plan and CPU-side checks

Status: PROVISIONAL plan (no live runs yet). Question: with the optimised payload (D-050) and the correct network traces, do the Ch3 class findings still hold? Final deliverable: one table, `Ch3 claim | holds? | numbers (mean +- sd, n) | trace set`.

Verified = checked in this session. Inferred = derived, not measured.

## 1. Run plan

All results are labelled "delay mode" (NetWaggle deferred). Rule (user): no measurements on real wifi, 5G or LAN links. All network numbers come from citable recorded traces replayed through the emulated delay mode.

Trace sets (each is one column of the final table):

| id | set | delay model |
|---|---|---|
| T1 | Ch3 wifi raw (`rtt_log.csv`, recorded) | RTT/2 + (payload - 20480 B) / 11.478 Mbit/s (fit of the recorded probe log) |
| T2 | Ch3 5G raw (`rtt_log_5G.csv`, recorded) | RTT/2 + (payload - 20480 B) / 0.526 Mbit/s (fit of the recorded probe log); this bandwidth is kept as a sensitivity row only once T3 is primary |
| T3 | "5G" (published Irish 5G dataset, driving sessions) | RTT/2 + payload / uplink(t); uplink(t) = the per-second DL_bitrate series scaled to a 13.6 Mbit/s uplink level (COVEX D75). Reported simply as "5G" |
| T4 | Ch3 5G normalized (parity row only) | as T2 |
| edge | "on-prem wired edge": recorded wired-link ping trace (`edge_lan.txt`), RTT/2 only (about 0.3 ms), no further delay | RTT/2 |
| device | none | real link only |

T3 details (decided by the user; the scaling anchor is my assumption, to confirm):
- Scale: multiply every second of the DL series by 13.6 / 9.578, where 9.578 Mbit/s is the pooled median of the 16 driving sessions (verified in section 2). This gives p10 / p50 / p90 of about 1.27 / 13.6 / 146 Mbit/s. Anchoring on the mean instead would give a different level; D75 only names 13.6 Mbit/s.
- RTT: no carry-forward. For each second, draw from that session's own measured PINGAVG values (sessions with no pings need a rule: not yet defined, see section 6).
- Outages: the session's empty seconds (no row) are outages; a message sent in an outage waits until the next second with data.

### Class C (live, closed loop, old scenario `runners/sc`)

Device-tier fix (done, commit on w-w9): the old Orin detector path applied the wifi/5g trace delay to the leg to the Orin (`OrinDetector`, `serve_device`), i.e. the device tier saw an emulated network. The leg is now the real link only; the device-to-cloud hop (`cloud_exchange`) is unchanged. Consequence: **dd has no emulated network, so it needs one network condition (none), not three.**

| block | cells | reps | runs |
|---|---|---|---|
| primary | dd (none) x 2 ctrl; dc, cd, cc x {T1, T2, T3} x 2 ctrl | 5 | 10 + 90 = 100 |
| T2 sensitivity (D-051 probe fit vs 5G) | dc, cd, cc x 2 ctrl | 5 | 30 |
| T4 parity | dc, cd, cc x 2 ctrl | 5 | 30 |
| total | | | 160 |

Per-run time 2.2 min (W8 measurement; includes CARLA start). ETA: primary 220 min (3.7 h); all 160 runs 352 min (5.9 h). Runs are serial on one CARLA. Exclusive resources: 3090 Ti CARLA (not allowed yet), device_b for dd and dc (60 runs: 10 + 30 + 20), A6000 through `runners/gpulock.sh` for cd and cc (100 runs; W3 has priority). Interleave conditions rather than running them in blocks (SOP 7.5), and save frames for rep 1 of each new cell only. 5 reps first; add reps only for cells whose interval overlaps a Ch3 claim.

Dependencies: payload screen result (W3, q75/q85/q90/q95, W8 defines it); W8 payload-aware delay and edge trace merged; depth encoding decision (section 3); uplink-trace decision (section 2); CARLA permission.

### Class A and B (frame replay, W5 evaluator, CPU plus A6000 for re-inference if W5 needs it)

| class | cells | reps/offsets | notes |
|---|---|---|---|
| A | device yolo11n, yolo11m (none); edge (no emulated delay); cloud x {T1, T2, T3, T4} | 5 saved runs x 5 seeded trace start offsets | payload = JPEG + depth at the chosen encoding; log payload bytes per frame |
| B | device (none); edge (no emulated delay); cloud x {T1, T2, T3, T4}; 40 mph car and 20 mph person; two variants for the control-loop rate (see section 4, B loop rate) | same | replay counts depend on W5's evaluator; time per cell not measured here (inferred: minutes, CPU). B replay numbers are held until the user answers the loop-rate question |
| B live spot check | 3 runs on device_b (device tier, rep seeds 1 to 3), compared with replay of the same frames | 3 | about 3 min each (inferred); device_b exclusive via `runners/orinlock.sh`, A6000 only if a cloud server is needed |

Replay is only accepted if its device-none cell reproduces the live B runs within the live sd.

## 2. Trace-loader check (verified)

Dataset is on this machine (no download needed): `uccmisl/5Gdataset`, 83 CSVs, 23 MB, in the FM-switching working copy under `results/cost/e31_network/raw/irish5g/5G-production-dataset/` (Download/Driving: 16 sessions, 27,591 rows). The `e31_network.py` in the archive copy and the working copy are byte-identical. Public source (not needed): https://github.com/uccmisl/5Gdataset (GPL-3.0).

Check script: `analysis/covex_trace_check.py` (imports COVEX `load_session` unchanged; other columns are read by presenting it a copy of the CSV with that column swapped into `DL_bitrate`). Run: `python analysis/covex_trace_check.py <FM-switching working copy>`.

Output (per-second bins, State D, value > 0, as COVEX does):

| column | n used (s) | p5 | p10 | p50 | p90 |
|---|---|---|---|---|---|
| DL_bitrate (Mbit/s) | 23,102 | 0.044 | 0.895 | 9.578 | 102.898 |
| UL_bitrate (Mbit/s) | 23,134 | 0.003 | 0.017 | 0.093 | 0.234 |
| PINGAVG (ms) | 1,948 | 67 | 68 | 80 | 115 |

- Committed COVEX values (`results/cost/e31_network/e31_summary.json`): p10/p50/p90 = 0.8954 / 9.5775 / 102.8978 Mbit/s. **Downlink reproduces exactly.** So the committed percentiles are downlink, as FM-switching N2 found.
- Outages: no raw row has CellID -1. The loader's -1 comes from empty one-second bins: 4,105 of 28,551 seconds (14.4%) are gaps (this is the outage definition to use). State I rows: 203; V/VD rows: 637 (video states, kept out by the State == D filter).
- PINGAVG is populated in only 1,986 of 27,591 rows (7.2%), median 80 ms (Ch3 5G raw p50 is 121 ms). Missing RTT is drawn per second from the same session's own pings (user decision, no carry-forward); sessions with no pings are not covered by that rule (open).
- **Why the raw uplink column is not used for T3 (resolved by the user decision).** In the Driving files UL_bitrate is the traffic on the uplink while the phone downloads (TCP ACKs), not link capacity: p50 85 kbit/s, p99 418 kbit/s, max 1.6 Mbit/s; it moves with the download (corr 0.54 with DL). Across the whole dataset (Download, Amazon_Prime, Netflix) the UL max is 6.9 Mbit/s. Used literally, a 100 kB frame takes 8.6 s at the median (Ch3 probe fit: 1.5 s at 0.526 Mbit/s). The dataset has no uplink-capacity test. Options for the user: (a) use UL_bitrate as given and say it is a lower bound; (b) use the DL_bitrate time series scaled to a 13.6 Mbit/s uplink level; (c) measure uplink on the real 5G link (now ruled out). **Decided (user): option (b)**, see the T3 definition in section 1.

## 3. Depth encoding comparison (blocked: no depth data on disk)

Searched `$CLASPR_SSD/results_media`, `$CLASPR_SSD/{profile,vlm_frames,frames_clean_sb,w6_classb,navsim}`, `results/SA`, `results/SC` and W1/W8 trees. Saved media are RGB JPEG (about 46,000 files) and videos only; no depth maps (no `.npy`, `.npz`, `.exr` or depth PNG) exist for Class A or C. The 166 to 170 kB depth PNG sizes in `classc_notes.md` come from old logs, not files.

Approved by the user: save about 50 depth frames per class (A and C) in rep 1 of the first A and C smoke, as float32 `.npy` on `$CLASPR_SSD` with the matching ground-truth distances. That needs CARLA, so it waits for CARLA permission. Then compare (a) 150 m clip + 16-bit PNG, (b) same with 2x downsample, (c) 8-bit at 150 m: distance error against ground truth and against the current 16-bit/1000 m encoding, PNG size, and the effect on Class A speed MAE (current noise: 0.21 to 0.88 m/s, sd 0.11 to 0.37, n=5) and Class C gap error.

Analytic part only (inferred, not data): quantization step 16-bit/150 m = 2.3 mm; 16-bit/1000 m (current) = 15 mm; 8-bit/150 m = 0.588 m (rounding error rms 0.17 m, max 0.29 m). The 8-bit option's error is therefore far above the 1.5 cm of the current encoding and is only acceptable if it stays below the Class A and C distance noise, which has to be measured. Downsampling error depends on depth edges at the target and cannot be derived without frames.

## 4. Ch3 claims to test (user list, Ch3 pp. 19 to 41)

Plotted values (Figs 3.5, 3.8, 3.10) need the raw Ch3 logs; claims marked RAW cannot get a numeric comparison without them. Our values will be reported as deviations from the claim, with mean +- sd and n.

Differences between the Ch3 setup and ours (flagged, not fixed):
- A: Ch3 device was a Raspberry Pi 5 running YOLO11n.ncnn (about 150 ms), ours is the Orin (TensorRT); Ch3 edge YOLO11l.engine and cloud YOLO11x.pt match ours in model; Ch3 cloud GPU was an RTX A5000, ours an A6000.
- B: camera 10 fps, Tmax 100 ms; Audi car, Carla Cola truck, Kawasaki Ninja at 20/40/60 mph; static obstacle about 300 m ahead plus pedestrian, bicycle, car at 40 mph; device Orin YOLO11m, cloud YOLO11x, control always local; RTT from 20 kB frames to AWS us-west-2-lax-1a over urban wifi plus 5G (baseline median 22 ms, tail 55 to 65 ms).
- C: device Orin, cloud A5000; latency modelled from AWS EC2 t2.xlarge N. California (not wifi/5G traces); YOLOv8 + SORT/DeepSORT, Frenet planner, PID/MPC; device = YOLOv8s+SORT+PID, cloud = YOLOv8x+DeepSORT+MPC; image 512x920; LV-FV gap 15 m. Ours: 0.9.15 port, headway law d0 + h*v on the perceived gap, 960x512 (or engine size per grid), so C numbers carry a controller and scenario difference.
- Replay evaluates B and A on saved frames, so the A5000-vs-A6000 difference enters every cloud timing.

**B loop rate (pending with the user).** The thesis fixes a 10 fps camera and never states the control loop rate. The read-only trace by the coordinator found the controller identical everywhere and brake-received-to-stop distance dependent on loop rate: original rerun about 20 m, CLASPR about 20 m, Ch3 stored about 27 m, CADET at 10 to 50 Hz 27 to 29 m. Plan: replay B under both variants (loop rate as in CLASPR, and as in Ch3 stored / CADET) and show both; hold the B replay numbers until the user answers.

| # | claim | tested by | raw Ch3 logs needed | limits with our setup |
|---|---|---|---|---|
| A1 | Cloud YOLO11x first detection > 50 m | Class A replay, cloud x T1 to T4; our current 57.1 +- 2.1 m (n=5, `class_a_results.md`) | no (threshold) | none |
| A2 | Edge YOLO11l first detection about 38 m, about 1.5 s after cloud | Class A replay, edge; our current 53.9 +- 4.4 m | RAW for the 1.5 s gap | our edge is the A6000 with no emulated delay; edge delay is an open question |
| A3 | Edge speed error about 2x cloud, absolute about 1 m/s | Class A replay, speed MAE; our current 0.31 vs 0.21 m/s | RAW for the plotted ratio | Ch3 speed estimator had a stub (see `docs/scenarios.md`), so a numeric match is not expected |
| A4 | Device YOLO11n detects only within 20 m (< 3 s window); speed unreliable | Class A replay, device_yolo11n; our current 36.9 +- 1.0 m, 11 estimates | RAW | **not testable as the same system**: Ch3 device is a Pi 5 NCNN (about 150 ms); ours is the Orin. We can only report the Orin result as a deviation |
| A5 | Ordering cloud > edge > device on both metrics | Class A replay, all tiers | no | the device row differs (Orin vs Pi) |
| B1 | Cloud brakes earlier and stops farther than device at all speeds and vehicles; cloud detects about 20 m earlier | Class B replay, 20/40/60 mph x car/truck/motorcycle, cloud x T1 to T4 vs device; Ch3 stored 40 mph car: detection +18.3 m, brake +22.7 m, stop +22.0 m (n=10) | RAW for 20 and 60 mph cells | loop-rate variants; A5000 vs A6000; 3 live device_b spot checks |
| B2 | Device stops near or inside the unsafe zone at 40 and 60 mph | Class B replay, device cells | RAW for the zone | needs a unit definition of the unsafe zone from Ch3 |
| B3 | Tail latency 55 to 65 ms: first detection unchanged; cloud degrades at high speed; high-speed truck on cloud unsafe; brake-reception distances overlap | Class B replay with the tail-latency traces (T1, T2, T3 tails) | RAW | the tail comes from our recorded traces, not the Ch3 AWS tail |
| B4 | Concurrent load 0 to 10 co-located servers: device latency spikes 100 to 150 ms; cloud scales better but violates at 60 mph; device fails at 40/60 mph | **contention test** needing exclusive GPU and Orin load (e.g. `scripts/gpu_load_worker.py`, `multi_tenant.py` on w8-classc) | RAW | cannot be replayed from frames (needs live contention); scheduled live only |
| B5 | Obstacle size at 40 mph: smaller obstacle detected later on both; cloud more resilient | Class B replay, pedestrian/bicycle/car at 40 mph | RAW | none |
| B6 | A5000 inference about 85% lower than Orin across YOLO11 sizes; YOLO11m (device) and YOLO11x (cloud) meet Tmax 100 ms | W3 profiling (A6000 vs Orin, `orin_profiling.csv`) | no | **A5000 vs A6000 caveat**: ours is an A6000, so the ratio is reported for the A6000 and not as an A5000 reproduction |
| C1 | dd: following-distance error settles about 2 m; mean jerk about 0.08 m/s^2 (lowest) | Class C live, dd (none) | RAW for plots | our jerk is real jerk (m/s^3) and `ctrl_rate_legacy` is not comparable (class_c_results.md 7); unit mismatch must be stated |
| C2 | dc: oscillations from stale control; jerk comparable to dd | dc x T1 to T3, PID and MPC | RAW | different controller and gap law |
| C3 | cc: occasional error valleys, inconsistent; highest jerk | cc x T1 to T3 | RAW | Ch3 cloud used modelled EC2 latency, ours uses recorded traces |
| C4 | cd: delayed perception hurts distance error; jerk slightly better than cc | cd x T1 to T3 | RAW | same |
| C5 | Ordering: dd best overall | all four cells x T1 to T3 | no | ordering only |
| C6 | On-device MPC about 9x cloud MPC latency; SORT about 2x DeepSORT speed; YOLOv8s about 60% lower latency than YOLOv8x on device | `control_ms`, tracker and `infer_ms` columns in the Class C runs (stage timings), Orin vs A6000 | no | needs both tracker variants and YOLOv8s/x on the Orin as extra cells (not in the grid of section 1) |

Stored Ch3 Class C files (`class_c_ch3_stored.csv`) hold actual and perceived distances only (steady gap about 20 to 22 m, DeepSORT offset 2.3 to 2.4 m); they support the distance-error claims but contain no jerk.

## 5. Probes

Dropped by user rule: no wifi (or any link) probe is run. The 11.478 and 0.526 Mbit/s fits come only from the recorded Ch3 probe logs (`probe_logs/rtt_log.csv`, `rtt_log_5G.csv`, 20480, 40960, 512000 B). The 5G fit is loose at 40 KB (+40%); this is reported as a limitation of the recorded data.

## 6. Open questions, ranked

1. B control-loop rate (user pending); B replay numbers are held until then.
2. (closed) Edge = on-prem wired edge, recorded ping trace as input.
3. (closed) Scaling anchor = median, no cap, one cell re-run with a 50 Mbit/s cap; sessions without pings borrow from the pooled pings of the others (flagged). All 16 driving sessions have pings, so nothing is borrowed.
4. (closed) No Ch3 raw logs exist: claims are scored against the approximate numbers in the thesis text; claims that need Figs 3.5, 3.8, 3.10 are approximate.
5. Extra cells for C6 (SORT vs DeepSORT, YOLOv8s vs x on the Orin).

## 7. Partial claim table (replay, CPU only; details in `results/summaries/ch3_replay.md`)

Ch3 numbers are the approximate values of the thesis text (no raw logs exist). Our values: mean +- sd, n = replays (5 recordings x 5 trace seeds; none rows n = 5). Distances are bumper gaps, about 3.4 m below the logged distances (offsets cancel in cloud-minus-device differences). Trace sets: none, wifi (T1), 5g_raw (T2), 5g (dataset, T3), 5g_norm (T4); edge = on-prem wired. B uses the recorded trigger unless stated.

| claim | holds? | numbers | trace set |
|---|---|---|---|
| A1 cloud first detection > 50 m | yes for none and wifi; **no confirmed detection** on 5g_raw and 5g_norm (0/25 replays reached the 3-frame confirmation before the run ended) and on 13 of 25 5g replays | none 53.2 +- 2.3 (5); wifi 52.7 +- 2.4 (25); 5g 53.4 +- 2.5 (13/25 fired) | none, T1, T2, T3, T4 |
| A2 edge first detection ~38 m, ~1.5 s after cloud | no: edge 48.8 +- 3.9 (n=5, 25 with the wired link), +10.8 m above the approximate 38 m; cloud minus edge 4.4 m (about 0.4 s at 10 m/s), not 1.5 s | edge 48.8 +- 3.9 | wired edge |
| A3 edge speed error ~2x cloud, ~1 m/s | **not replayable** (speed estimates are per frame); live values (not replay): edge 0.31 vs cloud 0.21 m/s, ratio 1.5, abs 0.3 m/s | live, n=5 | none |
| A4 device YOLO11n detects only within 20 m | no for the Orin: 29.4 +- 5.8 m (n=5), YOLO11m 43.1 +- 1.5. **Orin, not like-for-like** (Ch3 device was a Pi 5 NCNN) | | device (real link) |
| A5 ordering cloud > edge > device | yes on first detection: 53.2 > 48.8 > 43.1 (11m) > 29.4 (11n); speed not replayed (live MAE 0.21 < 0.31 < 0.66 < 0.88 holds) | | none / edge |
| B1 cloud brakes earlier and stops farther than device; detects ~20 m earlier | direction holds for cars with no network, magnitude about 4 to 5x smaller: 40 mph car cloud minus Orin first detection +4.6, brake +4.0, stop +3.9 m (Ch3 +18.3 / +22.7 / +22.0); 60 mph car +1.3 / +2.1 / +2.0. With wifi the brake and stop advantage reverses: +1.2 first detection, -3.6 brake, -3.7 stop at 40 mph. Person at 20 mph: cloud detects 4.5 m later than the Orin. Under 5g the cloud fires in only 10/25 (rate trigger) or 3/25 (recorded trigger) replays | n=5 vs 5 (none), 25 (net) | none, T1, T3 |
| B2 device stops near or inside the unsafe zone at 40 and 60 mph | no: Orin stop gaps 67.7 +- 2.6 (40 mph) and 40.4 +- 5.3 m (60 mph), no collision; unsafe zone not defined in the repo | n=5 | device |
| B3 tail latency: first detection unchanged; cloud degrades at high speed; cloud and device overlap | first detection unchanged: yes (cloud 95.9 +- 1.6 none vs 92.5 +- 3.5 wifi). Cloud stop at 60 mph falls from 42.4 to 32.8 m under wifi (degrades with speed). Truck not recorded: not testable | n=5 / 25 | T1 |
| B4 concurrent load | not replayable (GPU contention, live later) | | |
| B5 smaller obstacle detected later, cloud more resilient | detected later: yes (person 20 to 25 m vs car 92 to 101 m). Cloud more resilient: no at 20 mph person (cloud 24.9 vs Orin 29.4 m) | n=5 | none |
| B6 A5000 vs Orin inference | live profiling (W3), A6000 vs A5000 caveat | | |
| C1 to C6 | live, not yet run | | |

Under the recorded trigger the 5g_raw cloud tier never fires (0/25 for most cells): at 0.526 Mbit/s a 68 kB frame takes about 1 s and the k=3, W=0.3 s window cannot be met; the rate-aware trigger (k=2, W=0.5 s, D-008) fires 25/25 but late (40 mph car stop 38.7 +- 6.3 vs 77.0 +- 5.2 m with no network). On the 5g (dataset) trace 15 of 25 replays have no brake in the recorded window because of outages (19.1% of seconds, longest 629 s). 50 Mbit/s cap check (40 mph car, 5g, rate trigger): 10/25 fired in both; first detection 95.7 +- 2.3 both, brake rx 87.6 both, stop 69.3 both (sd 3.0 vs 2.8): the cap does not move the result.

Loop rate: unpaced braking curve (brake received to stop 19.7 m at 17.6 m/s) is the artifact variant; the paced variant is constructed to give 27 m, so it is not a confirmation. The live paced B runs must confirm 27 m.
