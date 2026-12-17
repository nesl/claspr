> NOTE: every Ultralytics-engine (_trt, _trt32) result below was measured square-vs-rect: PyTorch letterboxes 800x600 frames to a rectangular 640x480, the static 640x640 engine gets a padded square. Superseded pending the rect-vs-rect re-check; data kept. RF-DETR, Grounding DINO and OV-DEIM rows are not affected by this.

# Does TensorRT change what a detector sees? Sequence comparison (criteria fixed before any result was looked at)

Question: on the recorded 40 mph car approach sequences, do the TensorRT FP16 and FP32 engines detect the obstacle
later, or less often, than PyTorch? (device_b reported YOLO26m TRT FP16 keeping 49% of PyTorch detections at conf 0.1.)

Data: the 36 saved SB runs in `results/frames/SB_*` (4 cells x 9 runs; each has every captured frame, `gt_frames.csv`
gives obstacle distance and GT box). All runs are the same scenario, so the 36 sequences are NOT independent samples:
the effective n is smaller than 36 and differences between engines are mostly deterministic, not run-to-run noise.

Procedure (`runners/seq_parity.py`): each model runs once over all frames at a low floor, conf 0.1; the two
operating points are then applied to the detections afterwards:
* app point: the SB app rule (`runners/fm/server.py is_hit`): target class, box centre x in ROI 300-500, conf > 0.3.
* low point: same rule with conf > 0.1 (comparison with device_b).

Metrics, per model and per sequence, then summarised over sequences (mean +- sd, n):
1. first-hit frame and its obstacle distance (m); and the frame/distance where 3 consecutive hit frames have occurred
   (the `frames_3` trigger).
2. hit rate: fraction of frames with the obstacle visible where the rule is true; and detection retention =
   (number of SB-class detections of the engine) / (number of PyTorch detections), over all frames at the floor conf.
3. lateness: distance at first 3-frame trigger of PyTorch minus that of the engine (positive = engine triggers later,
   i.e. closer to the obstacle), over sequences where both fire; sequences where only one fires are counted separately.

Decision rule used to read the result: an engine is "equivalent" if the mean lateness is within +-1 m and its sd
over sequences is below 2 m, and retention >= 0.95. Anything else is reported as a difference.
Caveats fixed in advance: one scenario only (40 mph, car, ~220 m to 55 m), 10 fps captures, SB app thresholds used
for the SA app too because its operating point was not found in this repo.

## Results so far, UNVERIFIED PIPELINE MATCH between PyTorch and TRT paths (see 'Pipeline check' below when added) (yolo26 n, s, m; 36 SB sequences, `seq_parity.csv`; r0 and yolo26 l/x pending)
Lateness = distance of first PyTorch detection minus distance of the engine's (metres); negative means the engine detects EARLIER (farther away). Mean +/- sd over sequences with both detecting (n in brackets); retention = fraction of PyTorch-detecting sequences where the engine also detects (1.00 in every row).
- Trigger (3 consecutive hits) at conf 0.3, FP16 engine: yolo26n -4.3 +/- 7.4 m (35), yolo26s -5.8 +/- 10.3 (36), yolo26m -2.5 +/- 4.8 (36). FP32 engine for n and m: -4.3 +/- 7.4 (35), -2.8 +/- 5.0 (36).
- First hit at conf 0.3: -5.0 +/- 6.6 (n), -5.1 +/- 9.9 (s), -5.4 +/- 7.3 (m). At conf 0.1 the first-hit distance is dominated by single-frame hits at the first frames (220 m) and is not interpretable.
- Detections per run: yolo26m PyTorch 53.6, FP16 85.1, FP32 85.0; hit rate at conf 0.3 0.230 / 0.245 / 0.244; at conf 0.1 0.356 / 0.455 / 0.455.
- FP16 and FP32 engines agree with each other to within the noise, so the difference to PyTorch is not a precision effect. On the A6000 the engines detect MORE and no later than PyTorch, the opposite of the Orin finding (49% retention). Cause of the PyTorch/engine difference not established (a preprocessing or export-path difference is a hypothesis only).
- Caveat: the 36 sequences are one scenario; the sd across them is not an independent-sample sd; SB app rule (ROI 300-500, conf 0.3) applied; no SA operating point used.

## Pipeline check (yolo26m, PyTorch .pt vs static TensorRT .engine through the same `model.predict` call)
Verified from the predictor settings: imgsz 640, conf 0.25, iou 0.5, max_det 1000, no class filter, agnostic_nms False, RGB input and 0-1 scaling are the same for both. What differs: the PyTorch path letterboxes the 800x600 frame to a rectangular 480x640 tensor (rect inference), the static engine was exported at 640x640 and receives a padded square (preprocessed tensor shapes (1,3,480,640) vs (1,3,640,640)). So the earlier "TRT detects more / earlier" numbers compare different inputs and are superseded. Rect (480x640) engines are being built (FP16 `_trtr`, FP32 `_trt32r`) and parity, sequence parity and timing are being re-run rect-vs-rect (`*_rect.csv`).
Head and NMS (verified by the raw output shape of both models on the same square tensor): both give (1, 84, 8400), i.e. the classic head with NMS in post-processing, the same for PyTorch and TRT (the yolo26m export here is not an end-to-end/NMS-free head). A numeric raw-output comparison on an identical tensor was not completed; the rect-vs-rect parity below replaces it. Rect engines exist for yolo26 n, s, m, l, x (FP16 and FP32).

## Rect-vs-rect re-check (static 480x640 engines, yolo26 n/s/m/l/x; supersedes the square rows above)
Parity on the 200 frames (`trt_parity_rect.csv`, thresholds unchanged): all five FP16 rect engines PASS, matched 1.000 (CI 1.000-1.000), mean IoU 0.982-0.997, score corr >=0.9998, mean abs score diff 0.0015-0.0033, equal-count frames 0.995-1.000 (detections 33>34, 51>51, 49>49, 66>67, 85>85).
Sequence parity (`seq_parity_rect.csv`, 36 SB sequences, lateness = PyTorch distance minus engine distance, m; trigger = 3 consecutive hits at conf 0.3), FP16 engine: n 0.00 +/- 0.00 (35), s -1.26 +/- 5.90 (36; one sequence differs by 33.7 m), m 0.00 +/- 0.00, l -0.52 +/- 2.13, x -0.05 +/- 0.27. FP32 rect engine: n -0.08 +/- 0.46, s -0.94 +/- 5.62, m 0.00, l -0.43 +/- 2.08, x -1.17 +/- 5.75. Retention 1.00 everywhere. Against the pre-registered rule (mean within +/-1 m, sd <2 m, retention >=0.95): FP16 n, m, x equivalent; s fails on sd (one outlier sequence), l fails marginally on sd (2.13). At conf 0.1 the differences are single-sequence outliers (e.g. yolo26n FP16 max 91 m).
So the earlier square-engine differences (2.5-5.8 m earlier, +60% detections) were the preprocessing mismatch, not TensorRT or precision.
Timing, same rect input (`profile_det_rect.csv`, 200 frames x 5 reps, medians ms, PyTorch -> TRT FP16): n 3.74 -> 1.63, s 3.97 -> 2.13, m 5.64 -> 2.62, l 7.01 -> 3.10, x 10.74 -> 4.42.
Not yet redone rect-vs-rect: R0 (yolo11, yolov8), yoloe, worldv2, baked yoloe, and the SA cloud frames.
