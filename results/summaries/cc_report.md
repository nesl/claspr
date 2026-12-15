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

## dd vs dc discrepancy (evidence)
Verdict: no code bug; a one-off from the 640x640 engine's flaky detection plus the controller's 1 s dropout hold. The 960 engine is canonical for all Orin runs; the 640 runs are in `appendix_orin640/` (README, `orin640_runs.csv`). Full evidence (engines per run, identical detector path, replay of saved frames, 3-rep repeat without reproduction, definition of perception error) is in the notes section of `class_c_v2_results.md`.

## Dropout-injection sweep
dd/none PID with injected detection blackouts of 0.5/1/2/3 s at t_rel 7 s: 0.5 s harmless; 1 s stalls 2 of 3 runs; 2 s and 3 s stall all runs (gap RMS 38 to 92 m). Table in the notes; data in `appendix_orin640/dropout_sweep.csv`. The controller hold time (1 s) is logged in every run_meta (params.gap_hold_s; back-filled for earlier runs).

## Final state of the v3 grid
All 24 cells (dd, dc, cd, cc x none/wifi/5g x PID/MPC) have 3 reps, 960 engine, CARLA GPU0, fixed code; plus 6 v2.1 and 2 parity runs.
