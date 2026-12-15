# Scenario notes

## SA (Class A, surveillance) - PROVISIONAL geometry, for review

Config: `configs/scenarios/SA.yaml`. The Ch3 OpenLoop prototype had the target receding from the
camera, a stub speed estimate and a wrong depth decode (see `docs/internal/ch3_errata.md`), and the
thesis reference numbers are not backed by stored code, so this rebuild is the source for Class A.
The geometry below was chosen by the rebuild (not taken from the prototype) and is open to change.

- Map Town02, road 12: a straight stretch of 176 m (x from 5.5 to 181.5). Verified with the map API:
  lane -1 centre y = 105.4 (heading -x, yaw 180), lane 1 centre y = 109.5, lane width 4 m.
- Camera: static, unattached, at (14, 101.6, 5.0), yaw 0, pitch -3, looking along +x at traffic
  approaching in lane -1. RGB and depth sensors share pose and intrinsics: 800x600, FOV 90
  (f = 400 px), sensor_tick 0.1 s. The camera is 3.8 m to the side of the lane centre and 5 m up.
- Target: `vehicle.audi.a2` spawned in lane -1 at x = 154 (140 m from the camera), yaw 180, constant
  10.0 m/s toward the camera. Physics stays on. The client re-applies `set_target_velocity` along
  the lane heading on every loop iteration; the ground-truth speed from every world snapshot is
  logged (`ticks.csv`) and the deviation is reported in each run summary. The run ends when the
  3D distance from the camera to the target centre is <= 10 m (about 13 s, about 130 frames).
- World is asynchronous (no client ticks), same CARLA flags as SB.
- RGB and depth on the same frame: both sensors are spawned in one `apply_batch_sync` with the same
  `sensor_tick`, so their timers start together and they fire on the same server tick. The client pairs
  callbacks by `image.frame` and only emits complete pairs whose `image.frame`, `image.timestamp` and sensor
  transform are all identical (any other pair is rejected and counted by reason in `run_meta.json`, `events.json`
  and `summary.json`: `pairing`, `pair_rejects`); frame, timestamp and transform of each sent
  pair are logged and checked (100% identical). Spawning the sensors with separate calls gave zero common
  frames (depth one tick later), and `sensor_tick 0` (render every tick) slowed the server to about 5 ticks/s
  and broke real-time physics, so neither is used. There is no depth-timestamp workaround and no outlier rejection.
- Detection: COCO car, conf >= 0.3, 800x600 frames letterboxed to 640x480 (BGR arrays, ultralytics
  convention; the Ch3 prototype passed RGB). First detection = first processed frame with a
  detection whose IoU with the projected GT box is >= 0.3. Confirmed detection = 3 consecutive
  processed frames that match (with `latest_only` sending, processed frames are not necessarily
  adjacent camera frames). Distances are reported at capture time (true distance at the frame that
  was detected), as 3D camera-to-bbox-surface along the line of sight and camera-to-centre; the
  distance at reply time is also logged.
- Speed estimate: median depth in the central 20% (width and height) of the matched box, depth
  decoded client side as (R + G*256 + B*65536)/(2^24 - 1)*1000 m from BGRA bytes, back-projected
  with the static pose and f = W/(2 tan(FOV/2)); positions are stamped with the capture sim time;
  the speed is the norm of the per-axis least-squares slopes over a sliding window of 10 detections.
  Estimation starts at the first detection and needs 10 matched detections.
- Tiers (all local on flash, A6000): cloud = YOLO11x `.pt`; edge = YOLO11l TensorRT FP16 engine
  built on the A6000 (`runners/sa/build_engine.py`, input 480x640). The device tier (YOLO11n, Orin
  TensorRT) is TODO and waits for real Orin profiling; it is not run.

### Second speed estimator (SA)
Besides the central-20% depth estimator, `analysis/sa_postprocess.py` computes a ground-contact estimator:
the bottom-centre pixel (cx, y2) of the matched box is back-projected onto the ground plane z = 0 (road
height) with the static camera pose and intrinsics, then the same 10-detection sliding-window least-squares
speed is applied. Columns `est_speed_gc, error_gc, gc_x/y/z` in `speed_est.csv`; `speed_gc` in `summary.json`.
`python -m analysis.sa_reprocess results/SA` recomputes both from saved runs.
