# Agent cc: Class C v2 report

Full tables and figures: `results/summaries/class_c_v2_results.md` (headline table first), `class_c_v2_groups.csv`, `class_c_v2_runs.csv`, `class_c_v2_figs/`.

## What was built
- Kinematic profile leader (physics off, `set_transform` along the lane): launch ramp, 10 m/s cruise, decel to 5, hold, accel to 12; configured in `configs/scenarios/SC.yaml` (v2). Logged leader speed matches the commanded profile (RMSE about 0.1 m/s). Ego speed cap 15 m/s, start y=308 (the Ch3 start is too short).
- Constant-time-headway law (desired gap = 15 m + 1.5 s * v_ego) on the perceived bumper gap, used by PID and MPC; true gap, perceived gap and gap error logged separately; `controller=ch3_parity_*` keeps the vendored Ch3 path (zlib frames). stop_for_vehicles stays on.
- JPEG q90 RGB and lossless 16-bit PNG depth for non-parity runs; encode and decode times in the age breakdown.
- Network traces (none/wifi/5g, `runners/netdelay.py`, seeded start index, `delays.csv`) on the device<->cloud hop; for Orin device perception also on the Orin link.
- Device tier = real Orin: YOLO11m TensorRT FP16 (static 544x960 engine) as a remote detector service (`runners/sc/orin_det_server.py`); tracking, planning and control stay on the flash CPU. Cloud perception stays YOLOv8x on the A6000 (different detectors by design). Ch3 padding retired (option remains, unused).
- Camera path fix (cap->enc): integer depth conversion and parallel encode; CARLA GPU recorded as `carla_gpu` in run_meta.

## Runs
- v3 (final): 72 grid runs (dd, dc, cd, cc x none/wifi/5g x 3 reps x PID and MPC), 6 v2.1 runs, 2 Ch3 parity runs; CARLA on GPU0. 0 failed after retries (one 5g run had to be re-executed because its orchestrator was stopped).
- v3g1: 13 earlier runs with CARLA on GPU1 (kept separate). v2_prefix: padded-emulation runs (about 50 plus 6 v2.1). Old padded dd/dc are superseded, emulated=true.

## Findings
See the notes section at the end of `class_c_v2_results.md` (gap error offset of +3 to +6 m, filtered jerk 8 to 13 m/s^3, delay-driven limit cycle, 640 engine failure, camera path cause, v2.1 mixed result, Ch3 parity weakness).

## Housekeeping
Orin detector service stopped, engines kept on disk in `~/claspr/models`; CARLA container removed. Everything is under `/home/pragya/claspr-wt/cc` (branch w-cc).
