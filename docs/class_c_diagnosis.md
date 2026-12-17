# Class C diagnosis: why the closed loop shows no placement effect

Status: analysis of existing data only. No run, no service, no result file was touched. Written 2026-12-16 by the W4 sub-agent for the flash lead.

## Result

1. The world timing (D-006) is a minor cause. In 63 of 66 runs the simulator ran at 0.99 to 1.00 of wall time. Three runs ran slow (0.37, 0.56, 0.78), and in them the sim saw only 40 to 60 percent of the wall latency. They sit inside published cells.
2. The main cause is the metric and the scenario. The minimum gap in SC_stress is not a reaction-limited number. In all 45 runs it is the standstill gap after both cars have stopped (17.1 m, law offset d0 = 15 m). It does not move with control delay (slope -0.004 m per 100 ms, r = -0.01, p = 0.95, n = 45). SC_harsh has the same floor (d0 = 6 m, min gap about 5.5 m in 8 of 12 runs).
3. The second cause is the design. The same wifi or 5g delay (mean 22 or 42 ms per frame) is injected for every placement, so placement differs only by compute time. With a fast detector that is 0 to 30 ms, against a fixed 150 to 200 ms of sensing, queue, encode and tick wait.
4. A placement effect does exist, but only in a cruise-following metric, and only for one pair. yoloworld_orin vs yoloworld_edge (same model, none network, n = 3 each): gap RMS +1.30 m, p = 0.004, control age 253 vs 172 ms. It is gone with wifi (p = 0.28) and 5g (p = 0.18) and it never reaches the minimum gap.
5. The headway law is slow (loop gain 0.6 per second, about 1.7 s time constant) next to the delays (0.15 to 0.4 s). It holds the cruise gap whatever the delay, so it masks delay. Delay acts only in the brake transient (about +0.5 m of gap closing per 100 ms, r = 0.32, p = 0.054, n = 36).
6. SC_harsh has n = 1 per cell and 12 of 45 planned cells. It cannot show or exclude a placement effect.

## Data used

- SC_stress: worktree `cc` (branch w-cc), `results/SC/st_*`, 45 runs (5 rungs x 3 networks x 3 reps), all non-suspect.
- SC_harsh: worktree `sch` (branch w-sch), `results/SC/sh_*`, 21 run directories, 12 with data and not marked suspect (1 rep per cell), 9 marked `.suspect` (Orin disk load window, M19) and left out.
- Per run: `ticks.csv`, `frames.csv`, `events.json`, `run_meta.json`. Code read: `runners/sc/run_sc.py`, `servers.py`, `pipeline.py`, `ch3/control/controller.py`, `configs/scenarios/SC_stress.yaml`, `SC_harsh.yaml`, `configs/network.yaml`.
- Run provenance is mixed: 7 code hashes across the 66 run dirs, 22 recorded with a dirty tree. Runs are compared as if the same code, which is an assumption.
- Method: per-run statistics from the ticks and frames files, then means and sd over the 3 reps of a cell. Welch t tests where stated. Analysis scripts were run from a scratch folder and are not committed.

## (a) Did the synchronous, wall-clock-ticked world hide latency?

How it works (read from `run_sc.py`): the sim thread ticks the world at 10 Hz paced to a wall-clock deadline and applies the newest control at each tick. A separate pipeline thread sends the newest frame whenever the previous reply is back (one frame in flight). Network delay is a wall-clock sleep inside the pipeline thread, before the send and after the reply. So the injected delay is wall time. It becomes sim time at the sim/wall ratio, and the sim thread is never blocked by it.

Numbers (66 runs: 45 stress, 21 harsh dirs):

| item | value |
|---|---|
| sim/wall ratio, median | 0.999 |
| ratio below 0.95 | 3 runs: st_yolov8x_cloud_none_r1 0.56, st_yolov8x_cloud_wifi_r0 0.78, sh_yolo11m_trt_orin_none_r0 0.37 |
| ticks more than 5 ms late, median / mean of run | 2 percent / 7 percent |
| runs with more than 15 percent late ticks | 7 of 66 (the 3 above plus st_yolov8x_cloud_none_r0, st_yoloworld_edge_5g_r0, st_yoloworld_edge_none_r1, st_yoloworld_orin_wifi_r2; the last four caught up and ended at ratio 1.00) |
| tick call itself | 1.4 to 4.4 ms median, so the 100 ms budget is lost in camera delivery (50 to 90 ms), not in the tick |

What the slow runs did: in st_yolov8x_cloud_none_r1 every iteration took about 175 ms (camera wait), so the sim advanced 0.56 s per wall second. Wall control age was 353 ms but sim control age 100 ms. Wall delays were compressed by 1 minus the ratio (44 percent here, 63 percent in the 0.37 run, whose wall age 538 ms is 100 ms in sim time). These runs are inside the stress cloud none and wifi cells (gap RMS sd 0.64 and 1.34 m, the largest) and the only harsh Orin none cell (yolo11m_trt_orin, min gap 5.4 m, age 564 ms in `sc_harsh.md`). That run ended 09:11, before the 09:44 suspect window, so it is not flagged. I propose marking it SUSPECT for timing.

Quantization: the control is applied at the next tick, so sim age moves in 100 ms steps. Wall control age minus sim control age is 58 ms on average (34 minimum), because the wall figure includes the camera wait inside the actuation tick. Mean apply wait is 47 to 50 ms (about half a tick). A 10 to 30 ms placement difference therefore shows up as 0 or 1 tick of 100 ms, never as a smooth shift. Over the 45 stress runs the mean sim age is 177 ms (none), 221 (wifi), 249 (5g), against 243, 277, 295 ms in wall time.

Verdict: the synchronous world did not hide latency in 63 of 66 runs. It distorted 3 runs and it rounds latency to 100 ms. It cannot explain the missing effect alone. D-043 is still sound because the slow runs and the rounding are artifacts of the wall-clock pacing.

## (b) Latency budget per placement

Source: all frames with an applied control in the 45 stress runs (n frames per cell 437 to 1137). Mean ms. Terms add up exactly to the control age (residual 0.0 ms).

- sense+queue: capture to start of encode (camera delivery and conversion, plus waiting for the single in-flight slot).
- encode: compress and pickle.
- network: injected up and down delay.
- remote: send to reply minus injected delay (decode, inference, tracking, planning, control, Orin RPC).
- apply wait: reply to the next tick.

| rung (tier) | net | n frames | sense+queue | encode | network | remote | apply wait | age mean (sd) |
|---|---|---|---|---|---|---|---|---|
| yolo11m_trt_orin (device) | none | 1015 | 56 | 16 | 0 | 65 | 30 | 168 (39) |
| | wifi | 1053 | 87 | 16 | 22 | 65 | 54 | 244 (42) |
| | 5g | 922 | 99 | 16 | 42 | 67 | 50 | 275 (57) |
| yoloworld_orin (device) | none | 1060 | 94 | 16 | 0 | 90 | 52 | 253 (37) |
| | wifi | 883 | 104 | 16 | 22 | 90 | 55 | 287 (112) |
| | 5g | 814 | 99 | 17 | 42 | 89 | 51 | 299 (61) |
| yoloworld_edge (edge_a6000) | none | 1078 | 59 | 15 | 0 | 58 | 39 | 172 (48) |
| | wifi | 1057 | 63 | 16 | 22 | 58 | 35 | 194 (65) |
| | 5g | 971 | 76 | 15 | 43 | 55 | 50 | 239 (69) |
| gdino_tiny_edge (edge_a6000) | none | 497 | 95 | 16 | 0 | 227 | 52 | 390 (55) |
| | wifi | 467 | 91 | 15 | 22 | 222 | 51 | 402 (52) |
| | 5g | 437 | 89 | 15 | 42 | 219 | 50 | 416 (60) |
| yolov8x_cloud (cloud perception, edge host) | none | 1137 | 98 | 13 | 0 | 59 | 62 | 231 (104) |
| | wifi | 972 | 91 | 17 | 22 | 73 | 46 | 248 (102) |
| | 5g | 1024 | 81 | 14 | 42 | 56 | 51 | 244 (53) |

Reading:
- Dominant term: for the four fast detectors it is sense+queue (56 to 104 ms) and remote (55 to 90 ms), then apply wait (30 to 62), then network (0 to 42), then encode (13 to 17). For gdino it is remote (about 220 ms).
- Pure inference is 15 to 20 ms for yolo11m (device), yolov8x (cloud) and yoloworld_edge, 44 ms for yoloworld_orin, 187 ms for gdino (none network). The Orin/edge/cloud contrast is only this term.
- Network is the same for every rung. Mean injected delay per frame: wifi 21.8 ms (p50 21, p90 24, p99 32, max 82), 5g 42.3 ms (p50 32, p90 67, p99 177, max 282). The cloud rung runs on the edge host, so no real distance is added.
- Network also lengthens the queue term (yolo11m: 56 to 87 to 99 ms), because a late reply keeps the single slot busy. The control age rises by 76 ms (wifi) and 107 ms (5g) for a mean injected 22 and 42 ms, an amplification of about 3.5 and 2.5 times.
- Frame rate falls from 9.9 to 9.5 and 8.0 Hz (yolo11m, none, wifi, 5g) and is 3.6 to 4.1 Hz for gdino.

## (c) Do SC_stress or SC_harsh show a placement effect?

SC_stress, n = 3 reps per cell (mean, sd in brackets). Closing = gap at brake start minus the lowest gap before the leader has been stopped 0.6 s.

| rung | net | gap RMS m | min gap m | closing m |
|---|---|---|---|---|
| yolo11m_trt_orin | none | 3.47 (0.19) | 16.88 (0.32) | 6.66 |
| | wifi | 4.53 (0.17) | 17.36 (0.15) | 5.75 |
| | 5g | 4.97 (0.25) | 17.31 (0.35) | 8.12 |
| yoloworld_orin | none | 4.60 (0.23) | 17.19 (0.37) | 6.85 |
| | wifi | 5.00 (0.23) | 17.28 (0.33) | 8.26 |
| | 5g | 5.09 (0.08) | 17.13 (0.14) | 7.96 |
| yoloworld_edge | none | 3.29 (0.29) | 16.99 (0.27) | 6.71 |
| | wifi | 4.14 (1.01) | 17.14 (0.42) | 6.67 |
| | 5g | 4.65 (0.39) | 17.18 (0.56) | 7.38 |
| gdino_tiny_edge | none | 6.37 (0.40) | 16.97 (0.61) | 9.91 |
| | wifi | 6.33 (0.35) | 16.76 (0.33) | 12.92 |
| | 5g | 6.34 (0.16) | 16.84 (0.59) | 14.83 |
| yolov8x_cloud | none | 3.29 (0.64) | 16.73 (0.22) | 6.79 |
| | wifi | 4.28 (1.34) | 17.26 (0.59) | 7.25 |
| | 5g | 4.56 (0.73) | 17.63 (0.33) | 6.92 |

- No collision in 45 runs. Minimum gap 16.2 to 18.0 m in every run.
- Why the minimum gap is flat: it occurs 8.0 s (sd 0.14) after the brake starts, when both cars are at about 1 m/s or less. It equals the standstill gap (final stopped gap 18.6 m, sd 0.6, against d0 = 15 m). The transient dip is never the minimum (transient low 21 to 26 m).
- Network effect: gap RMS rises 0.4 to 1.7 m from none to wifi or 5g for the four fast rungs and is flat for gdino. Cell means explain 83 percent of gap RMS variance (rung 65, network 13, mostly gdino and network). They explain only 35 percent of min gap variance; 65 percent is run-to-run noise.
- Placement, same model (yoloworld_orin vs yoloworld_edge): gap RMS +1.30 / +0.86 / +0.45 m for none / wifi / 5g (Welch p = 0.004 / 0.28 / 0.18). Only the first survives 9 comparisons (0.05/9 = 0.0056). Min gap +0.20 / +0.14 / -0.05 m (p 0.50 to 0.89). Closing +0.77 m pooled (p = 0.07).
- Placement, different models (yolo11m_trt_orin vs yolov8x_cloud): gap RMS +0.18 / +0.25 / +0.41 m (p 0.44 to 0.78), min gap +0.15 / +0.09 / -0.31 m (p 0.32 to 0.82). No effect.
- Control age against outcome (45 runs, brake window): min gap slope -0.004 m per 100 ms (r = -0.01). Closing slope +2.3 m per 100 ms with all rungs (r = 0.69, p < 0.001) but only +0.49 m per 100 ms (r = 0.32, p = 0.054, n = 36) without gdino. The large slope is the slow detector, not placement.
- Detectable difference at 80 percent power with the pooled within-cell sd (min gap 0.40 m, gap RMS 0.55 m): min gap 1.22 m at n = 3, 0.81 m at n = 5, 0.53 m at n = 10. Placement spans of 0 to 0.2 m in min gap cannot be seen at any of these sizes.

SC_harsh, n = 1 per cell, 12 of 45 planned cells (the 9 suspect Orin runs excluded). No spread can be computed.

| rung | net | gap RMS | min gap m | when the minimum happened (s after brake start) | control age ms |
|---|---|---|---|---|---|
| yolo11m_trt_orin | none | 1.45 | 5.42 | 6.9 (sim ran at 0.37) | 584 (sim 100) |
| | wifi | 1.69 | 5.66 | 6.9 | 195 |
| | 5g | 2.43 | 4.68 | 2.0 | 253 |
| yoloworld_orin | none | 1.87 | 5.49 | 7.0 | 241 |
| | wifi | 3.00 | 5.84 | 7.0 | 274 |
| yoloworld_edge | none | 1.51 | 5.54 | 7.0 | 145 |
| | wifi | 1.64 | 5.80 | 6.9 | 175 |
| | 5g | 2.22 | 5.81 | 7.0 | 245 |
| gdino_tiny_edge | none | 4.27 | 0.18 | 2.7 | 387 |
| | wifi | 3.97 | 5.49 | 3.4 | 397 |
| yolov8x_cloud | none | 1.55 | 5.55 | 7.0 | 143 |
| | wifi | 2.02 | 5.05 | 1.8 | 221 |

- Outside the gdino none run, min gap is 4.68 to 5.84 m. In 8 of 12 runs the minimum is the standstill gap (law d0 = 6 m, ego stops about 0.5 m inside it). In 4 runs it is a transient (gdino none 0.18 m, gdino wifi, yolo11m 5g, yolov8x wifi). The one near contact (0.18 m, reaction 1.2 s, 4 Hz) is a slow detector, since the same rung with wifi gives 5.49 m. It is one run.
- Across placements at none network the min gap spread is 0.13 m (5.42 to 5.55). At 5g, device 4.68 vs edge 5.81 m is one run each and can be noise (stress min-gap cell sd is 0.14 to 0.56 m).
- Brake reaction time is quantized to 0.1 s ticks (0.4 to 0.7 s in the none and wifi cells of the fast rungs).
- Harsh sensitivity of 1 m per 100 ms (YAML header, M15) is from single tuning smokes. In the 12 runs the min-gap against age slope is -0.004 m per 100 ms (r = -0.30, p = 0.34), the transient closing slope is -0.04 m per 100 ms (p = 0.91). Not confirmed, not refuted.
- `results/summaries/sc_harsh.md` header text states start gap 15 m, d0 7.5, h 0.75, brake -9. The config and run_cfg say 11.5 m, 6 m, 0.5 s, -10. The text is stale.

## (d) Is the headway law masking delay?

Control law (`ch3/control/controller.py`, parameters from the scenario files):
- Reference speed = leader speed estimate + kg x (gap - (d0 + h x v_ego)) + a small clamped integral term, clipped to [0, 15 m/s]. kg = 0.6 per second.
- The leader speed estimate is the ego speed plus the rate of change of the gap between frames, using each frame's own capture time. A stale frame is internally consistent, so at constant leader speed the delay does not shift the target.
- Planner: vehicle-stop zone 15 m (stress) or 9 m (harsh); the speed cap scales with distance inside the zone. M15 found the zone and the integral band stop the ego following closer than about 18 m at 10 m/s in stress.
- Fallback when the leader is lost: coast 2 s, then -1.5 m/s^2.

Consequences:
1. Standstill floor. Any run that ends with both cars stopped ends at about d0 plus an offset (stress 18.6 m, harsh 5.1 to 5.9 m), whatever the delay.
2. Low loop gain. With a first-order response of gain 0.6 per second, the phase lag from a 0.25 s delay is about 0.6 x 0.25 = 0.15 rad (about 9 degrees) at the gain crossover. This is a rough estimate that assumes the inner speed loop is much faster. I did not measure the inner loop. At this gain the law is stable for delays up to the order of 1 s or more, so 170 to 400 ms cannot destabilize it.
3. Cruise hold. Mean true gap minus desired gap in the 5 s before the brake (stress) is +2.2 to +3.7 m for the four fast rungs and +4.8 to +5.7 m for gdino. With network added it rises by 0.0 to 1.5 m (cloud 2.22 to 3.72 m with wifi), well inside the cell spread.
4. Delay shows only in the brake transient, as closing of the gap (+0.5 m per 100 ms in stress, no measurable effect in harsh with n = 12).
5. Answer to the question: yes in the tested range, the same controller holds the cruise gap and the final gap regardless of delay. This was tested for control ages 100 to 600 ms (sim age 100 to 395 ms). It was not tested beyond that.

## Causes, ranked

1. The outcome metric (minimum gap) is set by the standstill gap, not by reaction. Checked in all 45 stress and 12 harsh runs.
2. The network is identical for all placements, and compute differences are small and rounded to 100 ms ticks. Checked in the frames files and the run code.
3. The headway law is slow and feeds the leader speed forward. Part measured (cruise gap, transient), part estimated (loop gain).
4. Sample size: n = 3 (stress) and n = 1 (harsh). Min-gap differences under 1.2 m are not detectable at n = 3.
5. World timing: 3 of 66 runs distorted. Minor.

## Compared with the earlier chapter

The stored earlier numbers (`results/summaries/class_c_ch3_stored.csv`) show minimum centre-to-centre gaps of 13.85 m (local/local) and 11.67 m (cloud/local), one run each. Per SOP 3.6 these are not cited as evidence. I did not find how the earlier work delivered network delay by placement. If it gave only the remote placements a network delay (assumed, not verified), the present design removes that mechanism by applying the same delay to all rungs.

## What was checked, assumed, not done

Checked (from files): sim/wall ratio, late ticks and the camera wait for all 66 runs; sim and wall control age per frame; the latency terms for 45 stress runs; min gap and gap RMS per run; when the minimum happened; the control law and parameters; the network delay actually applied per frame.

Assumed: the 66 runs are comparable although 7 code hashes and 22 dirty trees are recorded; the first-order loop estimate (gain 0.6 per second, fast inner loop); the earlier chapter's network handling; sim age from tick times equals the delay the vehicle experiences.

Not done: no replay, no simulator, no test of the inner speed loop, no sweep of delay beyond 600 ms, no harsh statistics (n = 1), no check that the saved frames match the logs, no check of the v3 Orin runs in `class_c_v2_runs.csv` beyond the summary figures quoted here.

## Proposed changes (at most 3, not acted on)

1. Scenario, reaction-limited brake: shrink the standstill floor so the gap is set by reaction. Use d0 of about 2 m, planner zone at most d0 plus 3 m, and a start gap that leaves about 3 m of margin at 250 ms of control age. Fix the pass rule first: the min-gap difference to detect is 0.5 m, at 5 reps (detectable 0.8 m at the current spread, so use 10 reps or reduce the spread). Report closing during the brake as a second metric.
2. Scenario, placement-specific network path: give the device tier no link (or the real sim-to-device link of D-042 only), the edge tier a LAN trace and the cloud tier a wide-area trace (the public_cloud trace, p50 about 121 ms). Today the same 22 or 42 ms is added to every rung. Run in the async world of D-043 and log sim-time age at actuation and sim/wall per run, with a rule to mark runs below 0.95 as invalid.
3. Controller, a delay-limited variant: add a law with a higher gain (kg of about 2 per second) and no leader-speed feedforward, kept next to the current law as the baseline. Check the inner loop first so that the new gain does not oscillate on its own. This makes delay a first-order term in the cruise gap, not only in the brake transient.

## Proposed log rows (for the lead)

- M (PROPOSED): Class C diagnosis, this file; min gap is the standstill floor in 45 stress and 8 of 12 harsh runs.
- M (PROPOSED): sh_yolo11m_trt_orin_none_r0 ran at sim/wall 0.37 and st_yolov8x_cloud_none_r1 at 0.56, st_yolov8x_cloud_wifi_r0 at 0.78: mark SUSPECT (timing), keep on disk.
- Q (PROPOSED): is the network meant to differ by placement in Class C (see proposal 2)?
