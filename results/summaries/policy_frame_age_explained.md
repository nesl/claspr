# Why frame age at actuation differs between send policies

Data: device YOLO11m with Orin padding, 40 mph car, 10 fps camera, warm-up 10, 5 reps per row (results/SB, labels tw_latest,
tw_fifo = time_window trigger, f3_latest = frames_3). Age at actuation = brake applied minus capture time of the trigger
frame, decomposed from frames.csv, server_frames.csv and client_events.json (analysis/frame_age_breakdown.py). Means over reps,
trigger frame only except the first column (median over all sent frames).

| run label | n | age at send, median over frames (ms) | hold at client (ms) | uplink (ms) | queue wait (ms) | service (ms) | downlink + pickup (ms) | sum = age at actuation (ms) |
|---|---|---|---|---|---|---|---|---|
| tw_latest | 5 | 116 | 107 | 0 | 0 | 72 | 1 | 180 |
| tw_fifo | 5 | 68 | 69 | 0 | 14 | 72 | 35 | 191 |
| f3_latest | 5 | 116 | 123 | 0 | 0 | 71 | 2 | 196 |

## Reading

- latest_only sends at most one frame in flight: a newly captured frame waits at the client until the previous reply (ack)
  returns. Service time is ~72 ms (padded device), so the next frame is sent right after the ack and has already aged
  (median age at send 116 ms: up to one 100 ms camera period plus the wait for the ack). Send rate is ~7 fps, 58 of 130
  captured frames are dropped. Everything after the send is short (no queue, ~1 ms pickup), so age at actuation is
  hold (107-123 ms) + service (72 ms) + ~1 ms = 180-196 ms.
- fifo_all sends every frame right after capture (median age at send 68 ms, mostly loop and blocking-send time), so the hold
  term is smaller (69 ms), but frames now queue at the server: service is 72 ms and frames arrive every 100 ms at the
  camera rate, so the server falls behind (queue wait p90 193 ms, 10 fps send vs 7 fps for latest_only), and the reply
  lands while the client loop is busy sending queued frames (downlink + pickup 35 ms vs 1-2 ms). The trigger frame's
  own queue wait averages 14 ms, but the spread across runs is large.
- Net effect: the hold at the client under latest_only is replaced by queueing at the server under fifo_all; the totals are
  close (180 vs 191 ms here). In the first set of runs (frames_3 trigger, reported earlier) latest_only was 214 ms vs
  168 ms for fifo_all. The ordering is not stable across sets of 5 runs: the difference is within run-to-run variation
  (hold depends on the phase between camera ticks and ack arrival). What is robust is the structure: latest_only has
  larger age at send and a bounded, near-zero queue (e2e p50/p90 73/74 ms); fifo_all has a smaller hold but an unbounded
  queue tail (e2e p90 162 ms) and about 40% more frames processed.
- The time_window trigger needs 3 hits within 0.3 s of capture time. At 7 fps (spacing ~140-167 ms) that needs a close pair,
  so latest_only detects later than frames_3 (first detection 85.7 vs 90.7 m, brake received 77.5 vs 81.6 m, stop 60.1 vs
  63.7 m), while fifo_all (10 fps) satisfies the window more easily (83.3 m).
