# T2 report: Class A (SA) rebuild

## Built
- `runners/sa/{geom,client,server,run,batch,build_engine}.py`, `analysis/sa_postprocess.py`, `analysis/sa_summarize.py`, `tests/test_sa_geom.py` (6 tests: depth decode incl. byte order, camera round trip, box/ray/IoU, central depth, speed estimator on noisy constant-velocity data), `configs/scenarios/SA.yaml`, `docs/scenarios.md` (SA geometry for review), SA section in `docs/log_schema.md`.
- Runs: 5 reps x {cloud, edge}, all 10 ok on first attempt, CARLA 2200, server port 10100, each under the A6000 lock. Raw logs in the worktree `results/SA/` (gitignored, 347 MB; ticks, frames with GT, gt_actors, server frames, annotated frames, video.mp4); committed small files in `results/summaries/class_a_runs/`.
- Summary: `results/summaries/class_a_results.md` and `.csv`.

## Key numbers (mean +- sd, 5 reps; 3D distance to bbox centre at capture)
| | cloud YOLO11x pt | edge YOLO11l TRT FP16 |
|---|---|---|
| first detection (m) | 56.2 +- 3.9 | 51.8 +- 5.0 |
| confirmed detection (m) | 53.3 +- 3.5 | 45.2 +- 2.3 |
| speed MAE (m/s) | 0.33 +- 0.21 | 0.21 +- 0.11 |
| MAE 20-50 m / <20 m (m/s) | about 0.1 / 1.1 | about 0.1 / 0.5 |
| e2e latency mean / p99 (ms) | 24.7 / 32 | 18.1 / 26 |
| server inference (ms) | 12.6 | 5.0 |
| send fps | 9.85 | 9.97 |
| sim/wall | 1.000 | 1.000 |
| target speed mean abs dev from 10 m/s | 0.052 | 0.051 (max about 0.6) |

Versus thesis: cloud > 50 m reproduced; edge 38 m not reproduced (52 m first, 45 m confirmed); edge speed error not 2x cloud and well below 1 m/s; device tier not run. Details and caveats in class_a_results.md. Geometry not tuned.

## Decisions
- Geometry from the brief kept after verifying with the map API (lane -1 y about 105.4-105.5, yaw 180).
- Frames sent as BGR (ultralytics convention; Ch3 sent RGB). Engine built at 480x640 (what ultralytics letterboxes 800x600 to for the .pt), so both tiers see the same preprocessing.
- Sender thread (not inline send) so the iteration loop (about 1 kHz) keeps enforcing speed; zlib level 1 on the same wire format.
- RGB and depth sensors tick separately in the async world (depth is +1 frame, +0.033 s in 95% of frames). The depth image's own timestamp is used for the estimator window and logged next to the RGB timestamp.
- Speed = norm of per-axis least-squares slopes over 10 matched detections; official estimate computed in post-processing from GT-matched detections after first detection (the server also returns an online estimate over its own top detections, logged as est_speed_online).
- Confirmed detection = frame completing 3 consecutive matched processed frames (frames are not necessarily adjacent under latest_only).
- First speed-deviation snapshots (before first applied velocity) excluded from enforcement stats.

## Anomalies
- ultralytics AutoUpdate ran the SYSTEM pip during the first engine export and added numpy 2.2.6, sympy 1.14.0, onnxruntime-gpu 1.23.2 to `~/.local/lib/python3.10` (additive; not claspr-core). Left in place; user may remove. Also the first build went to the 3090 Ti (ultralytics overrides CUDA_VISIBLE_DEVICES from `device=`): killed, rebuilt on the A6000 with `device=1`, `YOLO_AUTOINSTALL=False`. Anyone exporting engines via ultralytics should do the same.
- Installed into claspr-core (pip lock): tensorrt-cu12 10.3.0 (+bindings, libs), onnx 1.17.0, onnxslim 0.1.100, onnxruntime-gpu 1.19.2. yolo11l.pt downloaded to ~/claspr_models (51 MB); engine at `~/claspr_models/engines/yolo11l_fp16_a6000.engine` (not committed, A6000-specific; versions TensorRT 10.3.0, CUDA 12.1, torch 2.2.0+cu121, ultralytics 8.3.253; in run_meta). Disk fell to about 64 GB during the session (other tracks).
- 4.6% of sent frames have no depth within +-1 frame (no position for those frames).
- Occlusion: pole and trees near the camera pose; target not occluded in the inspected runs, but the camera sits 3.8 m off the lane centre next to trees.
- Near range (<15 m) depth outliers from RGB/depth time offset; speed-error bins show it.

## Unfinished / status
- Device tier (YOLO11n) TODO in SA.yaml, not run. No other open items. CARLA container 2200 stopped.

## Questions (ranked)
1. Accept the provisional geometry (camera 140 m view, 800x600, FOV 90), or change it? Detection range is size-in-pixels limited, so tier differences are small here.
2. Should the speed estimator reject near-range outliers (or use depth from the same instant), or keep the as-specified method?
3. Remove the stray numpy/sympy/onnxruntime-gpu in `~/.local/lib/python3.10`?
