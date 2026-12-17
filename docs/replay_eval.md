# Replay evaluator (Classes A and B)

`analysis/replay_eval.py`, tests in `tests/test_replay_eval.py`. CPU only, no simulator, no model, no device.

## What it does

Takes the saved sequence of a recorded run and asks what would have happened with another model latency and another network.

Inputs
- A run directory (SB or SA) under the results root: camera frame times, the ground distance along the approach, the detection flag of each processed frame, recorded per-request times.
- Server time: a latency file (ms per line, e.g. `configs/latency/*.txt`) plus `--overhead-ms` (default 13, the fixed server sleep of the runner; use 0 for the `*_server_time_ms.txt` files that already include it), or `--mode recorded` to reuse the run's own times.
- Network: a NetWaggle-style trace (`configs/network/traces/*.txt`) read with `runners.netdelay.DelayTrace` (seeded start, separate up and down cursors, RTT/2 per direction).
- Class B only: a braking curve file (`--curve`, columns `speed_mps,brake_dist_m`). `configs/braking_curve.csv` is built from the recorded SB runs with `--make-curve RUN_DIR... --out FILE`; a new CARLA measurement replaces it by writing the same two columns.

Outputs (one JSON line per run): whether the trigger fired, requests made, the firing and first-detection frames, reply arrival time, time from first detection to reply, phantom flag (rule A of `analysis/phantom.py`). Class B adds brake-receipt time, bumper gap and speed then, braking distance from the curve, stopping gap and collision flag. Class A adds ground distance at capture and at reply arrival of the firing frame.

## How it picks frames

Send policy `latest_only` as in `runners/client.py`: the client is free when the reply (ack) arrives; it takes the newest captured frame not yet sent (waits for the next capture if none) and the frame leaves `--send-lag-s` later (0.065 s, the median time from ack to next send in recorded runs, 58 to 84 ms). Up delay, server time and down delay follow. The server handles one request at a time, so there is no queue. The trigger is `runners.trigger.Trigger` (default `time_window_rate`, k=2, W=0.5 s, D-008; `frames_3` for Class A), fed in server order with capture times and result times. Brake receipt is reply arrival plus pickup (`--pickup-s`, 0 by default; the recorded check uses the run's own, about 1 to 2 ms).

Gap at brake receipt comes from the recorded approach (constant speed), extrapolated at the last speed if the replay brakes after the recorded brake. Stopping gap = that gap minus braking distance at the speed then.

## Approximation to know about

A detection flag exists only for frames the recorded run processed (65 of 117 captured in one 40 mph run). Every other captured frame takes the flag of the nearest processed frame in capture time. A replay that sends different frames therefore sees guessed flags on some of them. This matters most for the k=3, W=0.3 s rule of the screen2 runs; a looser rule is less sensitive.

## Check against recorded runs

Method: `recorded_check` replays each run with its own recorded up, server and ack times and its own trigger rule, and compares with what the run logged. Data: 119 SB runs of the screen2 set that braked (82 without collision, 37 with), 10 SA runs.

| quantity | result |
|---|---|
| SB firing frame | exact in 70 of 119, within 1 frame in 105 |
| SB brake receipt time, replay minus logged | mean 0.000 s, 90th percentile of absolute error 0.20 s |
| SB stopping gap, no collision (n=82) | absolute error median 0.53 m, 90th percentile 2.2 m, max 4.5 m |
| SB stopping gap, collision runs (n=37) | median 1.6 m, 90th percentile 6.1 m, max 14.1 m |
| SA firing frame distance (3 consecutive matches) | exact in 10 of 10 |

Where it does not reproduce: (1) runs where the firing frame is off by one or more frames, from the guessed flags above and from the 0.1 s camera step against the real client loop; (2) collision runs, where the logged stopping gap is measured to the end of the run, not to rest, so it does not follow the curve (the curve uses only runs without collision); (3) speed at brake receipt for 60 mph is about 25.8 m/s and braking distance is 42.6 m, so 40 ms of timing error is 1 m of gap. The one-run test in `tests/test_replay_eval.py` allows 3 frames and 0.4 s for this reason.

The braking curve has 4 speed points (8.2, 17.0, 17.6, 25.8 m/s) and passes through the origin; speeds above the last point are refused.

Validation against live runs with changed latency or network is still to do.
