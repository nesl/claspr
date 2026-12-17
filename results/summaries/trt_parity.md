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
