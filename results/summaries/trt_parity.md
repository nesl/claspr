> NOTE: every Ultralytics-engine (_trt, _trt32) result below was measured square-vs-rect: PyTorch letterboxes 800x600 frames to a rectangular 640x480, the static 640x640 engine gets a padded square. Superseded pending the rect-vs-rect re-check; data kept. RF-DETR, Grounding DINO and OV-DEIM rows are not affected by this.

# TensorRT parity check: criteria (fixed before any result was looked at)

Question: does each FP16 TensorRT engine give the same detections as its PyTorch model on the 200 profile frames
(`runners/trt_parity.py`, backend default thresholds, SB classes only)?

Per frame, PyTorch detections are matched one-to-one to TensorRT detections of the same class by greedy highest IoU
(IoU >= 0.5 to count as a match). An engine PASSES only if all of these hold over the 200 frames:

| metric | threshold |
|---|---|
| matched fraction of PyTorch detections (recall of the engine against PyTorch) | >= 0.95 |
| mean IoU of matched boxes | >= 0.95 |
| frames with equal detection count | >= 0.95 |
| mean absolute score difference of matched pairs | < 0.05 |
| Pearson correlation of matched scores | >= 0.95 |

A failed row is flagged MISMATCH in the `trt_parity` column of `profile_det.csv` (rows are never dropped).
Detections near the confidence threshold can flip between runs even with a correct engine, so a MISMATCH is
a flag for a closer look, not proof of an invalid engine.

## Grounding DINO tiny TensorRT: failed, not shipped
Three tries on the 200 frames (frozen-text ONNX, option c wrapper): FP32, FP32 with TF32 off and FP16 engines all return 3 detections against 466 from PyTorch (matched 0.006, 95% CI 0.000-0.014), verdict MISMATCH (`trt_parity_gdino.csv`). The identical counts across precisions point to the wrapper or decode path, not to precision (cause not diagnosed). The engine code and backend were removed; the engines are kept as a note in `claspr_models/gdino_trt_FAILED_parity_all_options`. Grounding DINO is profiled on PyTorch only.

## OV-DEIM s TensorRT: failed, not shipped
Three tries (200 frames, PyTorch reference 269 detections; `trt_parity_ovdeim.csv`): FP16 engine gives 0 detections (matched 0.000); FP32 engine (TF32 on) 372 detections, matched 0.941 (CI 0.908-0.970), IoU 0.922, count agreement 0.55; FP32 with TF32 off 293 detections, matched 0.888 (CI 0.848-0.926), IoU 0.937, count agreement 0.675. All MISMATCH against the pre-set thresholds. The TRT code and backend were removed; engines are kept as a note in `claspr_models/ovdeim_trt_FAILED_parity_all_options`. OV-DEIM is profiled on PyTorch only (s 17.9, m 20.6, l 24.1 ms).
