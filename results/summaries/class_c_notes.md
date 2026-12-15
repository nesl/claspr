## Reading guide and headline findings

Grid: SORT+PID YOLOv8x (main, 3 reps per cell) and variants (MPC, DeepSORT, YOLOv8s; 3 reps each), placements device/device
and cloud/cloud, two leader modes (see below). 48 runs, seeds 1000+rep, all completed (5 failed attempts were retried, causes
fixed and logged). Mixed placements (device/cloud, cloud/device) were only bring-up tested (`results/SC/_dev`).

1. Leader modes. In CARLA 0.9.15 the physics-off leader obeys the Ch3 `WaypointFollower` and drives away at 15 m/s
   (`moving`). The stored Ch3 gap series (14-33 m, never diverging) are not consistent with that, so a `static` leader mode
   (speed 0, 45 s fixed run) is included. Neither mode reproduces the Ch3 20-22 m centre-to-centre steady gap.
2. `moving`: the ego (target 10 m/s, no gap control) cannot keep up; the leader is lost, the planner has no waypoints, the ego
   brakes and stands still, and the scenario ends by the 1 s stand-still condition after about 20 s. The "settled" gap is
   therefore 100-200 m and is not a following gap. Mean |jerk| is 12-14 m/s^3 for PID because of the throttle 1.0 / brake 1.0
   cycling around the 10 m/s target.
3. `static` (stop_for_vehicles=True): the ego stops about 8 m centre to centre (about 3 m bumper to bumper) from the
   leader with PID; MPC overshoots to about 4.3-4.6 m centre to centre (bumper gap -0.4 to -0.2 m, i.e. contact). Mean |jerk| 3-4.7 m/s^3 (PID), 8-9 m/s^3 (MPC); the maximum
   (about 160-360 m/s^3) is the single hard-brake event.
4. Perception error (perceived minus true centre-to-centre distance) is -2.3 m for SORT and DeepSORT in the static runs, which
   matches the Ch3 stored DeepSORT value (actual minus perceived 2.26-2.44 m). It is a geometric offset (depth measures the leader's rear
   face, the logged "actual" is the centre): against the rear face along the ego heading the error is 0.0-0.1 m
   (`perc err vs rear face`). In the moving runs the mean error varies more (DeepSORT device/device -7.7 +/- 6.7 m) because
   of wrong-object or lost-track frames at long range.
5. Latency: capture-to-actuation age is 245-360 ms (p50), dominated by the client-side zlib compression of the raw RGB and
   depth frames (about 90-100 ms per frame, as in Ch3) and the 10 Hz control application, not by inference
   (18 ms YOLOv8x cloud, 6 ms YOLOv8s, padded to 72 ms on the emulated device). Pipeline rate 4.4-7 frames/s.
6. Timing: sim/wall is 0.997-0.999 in every run; 0.3-1.6% of ticks started more than 5 ms late (client-side contention,
   recorded per tick in `tick_late_ms`).
7. `ctrl_rate_legacy` (Ch3 "jerk", controller units per second, 15-sample mean) is reported separately from real jerk and is not comparable to it.

