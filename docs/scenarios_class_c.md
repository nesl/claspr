# Class C (leader-follower): port of the Ch3 pipeline

Code: `runners/sc/` (runner, servers, orchestrator, leader scenario), vendored Ch3 modules in `runners/sc/ch3/`
and `runners/sc/third_party/` (SORT, nanonets DeepSORT, CARLA 0.9.10.1 `agents`, trimmed Ch3 `srunner`).
Analysis: `analysis/sc_postprocess.py`, `analysis/sc_ch3_stored.py`. Config: `configs/scenarios/SC.yaml`.
Log schema: `docs/log_schema.md` (Class C section).

## What is kept from Ch3
- Town01, ego `lincoln.mkz` at (396, 175, 0.3) yaw -90, leader `nissan.patrol` 30 m ahead on the same lane, physics off,
  Ch3 `WaypointFollower(15 m/s, avoid_collision=True)` then `StopVehicle(brake 1.0)`, end when ego within 20 m, ego
  standing 1 s, or leader drove 100 m (the Ch3 `srunner` behaviour classes are used unchanged, under py_trees 0.8.3).
- Camera 960x512 FOV 90 at (1.3, 0, 1.8) pitch -15, RGB + depth; world synchronous, 0.1 s steps; 4 s of idle ticks, then 15
  kick-off ticks at throttle 0.5, then the control loop.
- Pipeline per frame: YOLO (classes 1,2,3,5,6,7, conf 0.1, imgsz 512x960) -> SORT or DeepSORT -> depth location history
  -> linear prediction -> `WaypointPlanner` ('waypoints') -> PID or MPC controller (MPC target = `vel_list[-1]`, then the
  longitudinal PID (1.0, 0.0, 0.05)). Modules are the Ch3 files with the edits listed below.
- Two threads as in `async_runner.py`: simulation thread (tick, publish newest frame, apply the latest control once per
  new control) and pipeline thread (newest frame whenever the previous reply arrived; zlib-compressed raw frames, pickle,
  4-byte length prefix). Topology: client -> device server -> (cloud server), exactly as `local_server.py`/`cloud_server.py`.
- Replicated quirks: the detector keeps only the first box of the result with the label of the last box; RGB frames are fed
  to a BGR-expecting model; the tracker calls `predict()` again after `update()`; planner `stop_for_vehicles` etc. as stored
  in `params.py` (see below).

## Deviations (each is also logged as DECISION in the overnight log)
1. Environment: CARLA 0.9.15 server and client (Ch3: 0.9.10.1), Python 3.8, torch 2.2, ultralytics 8.3.253 (Ch3: ultralytics
   with torch 1.12). cvxpy 1.3.4 / osqp 0.6.7 (Ch3: 1.1.15 / 0.6.2).
2. Ego blueprint id is `vehicle.lincoln.mkz_2017` (0.9.15 name of Ch3's `mkz2017`).
3. The scenario is driven in-process: the Ch3 behaviour tree is ticked right after every `world.tick()` (Ch3 ticked it from a
   separate scenario_runner process in a `world.on_tick` callback). `CarlaDataProvider` debug CSV logging (hard-coded
   path) removed.
4. Pacing: Ch3 slept 1/fps and then ticked (period 100 ms + tick time). Here the simulation thread ticks on absolute 100 ms
   wall-clock deadlines (`pacing: deadline`, default) so that sim/wall = 1 when the tick fits; a tick that starts more than
   5 ms late counts as a missed deadline. `pacing: sleep_then_tick` reproduces the Ch3 loop.
5. The camera accessor waits for the image of the current tick (Ch3 returned whatever arrived last, possibly the previous
   tick's image).
6. `local_server.py` forwarded still-compressed frames to the detector in the 'local' perception case (only `cloud_server.py`
   decompressed); the decompression is done in both here.
7. Detector weights are a parameter (`detector_weights`, default `yolov8x.pt`; `yolov8s.pt` available); warm-up uses a blank
   frame instead of the missing `traffic-jam-getty.jpg`; `verbose=False`. Models are loaded lazily on the host that needs them.
8. Removed hard-coded debug file writes (`dist_sortpid_service.txt` in `world.py`), replaced pandas-per-call CSV logging in
   `ModuleCompletionLogger` by a plain append; paths and ports moved to `params.py` / `CLASPR_SC_PARAMS`.
9. Placement emulation: the device server and the cloud server both run on flash; the device pads the YOLO inference time up
   to a sample of `configs/latency/orin_yolo11m_server_time_ms.txt` (YOLO11m on the Orin from the Ch3 Class B data, used as a
   placeholder for YOLOv8x/s on the Orin: a model mismatch) and marks `emulated=true`; control on the device is not padded.
   The cloud is unpadded; no network delay (localhost); the Ch3 Class C links were real LAN/WiFi links.
10. Frames are logged and the camera/frame timing differs from Ch3 (Ch3 logged only `actual_distance`, `perceived_distance`
    and `acceleration` per sim millisecond key). New: real jerk from ego acceleration, bumper gap, per-frame pipeline age.
- 11. MPC: an IndexError from a too-short waypoint spline (not caught in Ch3, crashed the server) is handled like ValueError (brake 0.5, 'no more waypoints').
