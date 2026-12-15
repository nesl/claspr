# T1 report: Class B stage-1 screen

Branch ov-t1 (code and summaries committed; results/ raw runs and frames are not). Full tables:
results/summaries/screen_stage1.md and .csv (24 groups); per-run summary/events/run_meta: results/summaries/screen_stage1_runs/ (1.9 MB).
120 of 120 runs OK, 0 failures, no retries needed. Setup: audi.tt, latest_only, camera 10 fps, warm-up 10, time_window trigger
(k=3, W=0.3 s on capture wall time), 5 reps, seeds 1001-1005. Device = YOLO11m with Orin server-time padding (emulated, no network);
cloud = YOLO11x on the A6000, network none / wifi / 5g (trace delay line, RTT/2 per direction). sim/wall ratio 1.000 in every group.

## Headline (means over 5 reps; distance = ego y minus obstacle y, positive = before the obstacle)

| obstacle | mph | config | first det (m) | brake rx (m) | stop (m) | e2e p50/p90 (ms) | collision | unsafe stop |
|---|---|---|---|---|---|---|---|---|
| car | 20 | device | 93.8 | 89.9 | 85.9 | 73 / 76 | 0.00 | 0.00 |
| car | 20 | cloud/5g | 102.5 | 98.9 | 94.8 | 67 / 115 | 0.00 | 0.00 |
| car | 20 | cloud/none | 100.9 | 98.3 | 94.3 | 31 / 33 | 0.00 | 0.00 |
| car | 20 | cloud/wifi | 104.9 | 101.4 | 97.3 | 53 / 59 | 0.00 | 0.00 |
| car | 40 | device | 91.8 | 83.9 | 65.8 | 73 / 77 | 0.00 | 0.00 |
| car | 40 | cloud/5g | 103.6 | 95.5 | 77.8 | 69 / 132 | 0.00 | 0.00 |
| car | 40 | cloud/none | 99.3 | 92.9 | 75.1 | 32 / 36 | 0.00 | 0.00 |
| car | 40 | cloud/wifi | 97.1 | 89.8 | 71.8 | 55 / 60 | 0.00 | 0.00 |
| car | 60 | device | 88.3 | 76.5 | 34.2 | 73 / 78 | 0.00 | 0.00 |
| car | 60 | cloud/5g | 86.5 | 74.2 | 33.0 | 67 / 135 | 0.20 | 0.20 |
| car | 60 | cloud/none | 96.3 | 88.3 | 45.9 | 30 / 32 | 0.00 | 0.00 |
| car | 60 | cloud/wifi | 94.3 | 83.5 | 41.1 | 53 / 57 | 0.00 | 0.00 |
| person | 20 | device | 25.4 | 21.6 | 17.3 | 72 / 76 | 0.00 | 0.00 |
| person | 20 | cloud/5g | 22.7 | 19.2 | 14.9 | 66 / 113 | 0.00 | 0.20 |
| person | 20 | cloud/none | 27.3 | 24.6 | 20.4 | 30 / 31 | 0.00 | 0.00 |
| person | 20 | cloud/wifi | 26.0 | 22.8 | 18.5 | 52 / 57 | 0.00 | 0.00 |
| person | 40 | device | 24.4 | 16.8 | -0.7 | 73 / 76 | 0.80 | 1.00 |
| person | 40 | cloud/5g | 22.2 | 15.0 | -2.6 | 67 / 117 | 1.00 | 1.00 |
| person | 40 | cloud/none | 24.1 | 19.0 | 1.3 | 30 / 31 | 0.80 | 1.00 |
| person | 40 | cloud/wifi | 22.4 | 15.9 | -1.7 | 53 / 57 | 0.80 | 1.00 |
| person | 60 | device | 22.4 | 10.0 | -25.9 | 73 / 77 | 1.00 | 1.00 |
| person | 60 | cloud/5g | 23.6 | 12.0 | -25.9 | 66 / 124 | 1.00 | 1.00 |
| person | 60 | cloud/none | 24.2 | 16.2 | -25.4 | 30 / 31 | 1.00 | 1.00 |
| person | 60 | cloud/wifi | 24.3 | 13.3 | -25.9 | 52 / 56 | 1.00 | 1.00 |

## Findings

- Cars: no collisions and no unsafe stops except one (60 mph, cloud/5g, 1 of 5 runs; that group has first-detection sd 20 m, i.e. one run
  detected very late). Cloud (YOLO11x) detects the car earlier than the padded device (about 97-105 m vs 88-94 m) and so brakes earlier
  than the device on the car in 8 of 9 speed x network cells (brake rx +6 to +12 m). The exception is 60 mph cloud/5g (-2.2 m, driven by that one run).
- wifi and 5g do hurt the cloud relative to cloud/none but do not erase its lead over the device on cars. Applied one-way delays:
  wifi mean 11.1 ms up / 10.8 down (p90 12.9 / 12.1); 5g mean 21.5 up / 29-34 down (p90 29-32 up, 53-71 down). e2e p50 is 30 ms (none),
  53 (wifi), 67 (5g) versus 73 for the padded device; 5g has a heavy tail (e2e p90 115-135 ms, sd 27-55 across runs).
  e2e p50 shifts by about one mean RTT, as expected from the delay line. Brake distance is not monotone in network (for example
  at 20 mph wifi is farther than none): differences of a few metres are within the run-to-run sd (2-5 m, dominated by detection
  phase, not by delay).
- Pedestrian: detection range is short and nearly independent of tier: first detection at 22-27 m for all configs (the larger
  YOLO11x does not detect a pedestrian earlier than YOLO11m here). Consequently at 20 mph every config stops (one unsafe stop, cloud/5g, gap < 5 m),
  at 40 mph collision rates are 0.8-1.0 for every config (device 0.8, cloud none 0.8, wifi 0.8, 5g 1.0), and at 60 mph all 20
  runs collide. At 40/60 mph cloud vs device differences on pedestrians (-2 to +6 m brake distance) are inside the noise and
  do not change the outcome; 5g is no better than the device. The pedestrian scenario cannot discriminate placements above 20 mph at this camera/ROI setting.
- Pedestrian at 60 mph: stop distance about -26 m = the run ended by the "passed obstacle" rule (ego never stopped before the obstacle plus 20 m);
  brake still engaged earlier, but the physics-off obstacle does not stop the ego (footprint overlap is the collision definition).
  Impact speed in those runs is in summary.json (impact_speed_mps).
- Time_window vs frames_3: 1b (device, latest_only, 40 mph car, n=5) shows first detection 85.7 vs 90.7 m, brake rx 77.5 vs 81.6 m,
  stop 60.1 vs 63.7 m, i.e. about 4 m later with the window (at about 7 fps sending, three hits need a close pair of frames; see
  runners/trigger.py). In the full screen the effect is not consistent: comparing reps 1-4 of the earlier frames_3 screen
  (results/_SB_screen_frames3_old, 16 runs) with the new one, 40 mph car stop distance moves device +2.7 m, cloud/none -2.9 m,
  cloud/wifi -8.9 m, cloud/5g +2.4 m, with per-group sd of 2-5 m on n=4. Conclusion: no reliable systematic effect at the screen
  level; at most a few metres, which is the same size as run-to-run variation. fifo_all (10 fps send) satisfies the window more
  easily than latest_only (brake rx 83.3 vs 77.5 m in 1b).
- Frame age: see results/summaries/policy_frame_age_explained.md. latest_only: hold at client 107-123 ms + service 72 ms (device);
  fifo_all: smaller hold, server queue tail instead. Ordering of age at actuation (180 vs 191 ms time_window; 214 vs 168 ms in the first frames_3 set) is not stable.

## Anomalies and decisions

- DECISION: the obstacle is not destroyed on brake receipt (Ch3 did); collisions are counted from the sensor or footprint overlap because
  CARLA raises no collision event for a physics-off actor. Impact speed is the last loop speed sample (up to 20 ms stale).
- Sim/wall ratio is 1.000 for all groups; no CARLA failures; CARLA restarted every 15 runs by the driver.
- Device vs cloud compute here are both on the A6000; "device" timing is emulated by padding the server time to Orin samples (emulated=true).
- Early runs were slow in wall time (lock shared with other tracks) but this does not affect sim timing.
- Saved frames for the 40 mph car runs (4 configs x 5 reps, new screen2 runs) are in results/frames/<run_id>/ (not committed);
  results/frames also still holds frames of the 16 earlier frames_3 screen runs (labelled screen1, same scenes).
- Old 16 frames_3 screen runs: results/_SB_screen_frames3_old.

## Re-run of 1b (device, 40 mph car, n=5, time_window unless noted)

See results/summaries/xcheck_B_device_policies.md.

## Frame age explanation

See results/summaries/policy_frame_age_explained.md (decomposition into hold, uplink, queue, service, downlink and pickup).

## Reproduce

`python -m analysis.run_screen` (screen), `python -m analysis.run_screen --matrix 1b`, `python -m analysis.screen_summary`,
`python -m analysis.compare_policies results/SB --out ...`, `python -m analysis.frame_age_breakdown results/SB --out ...`.
