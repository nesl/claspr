# Rect-vs-rect TensorRT FP16 results (static 480x640 engines vs PyTorch rect input)

Same preprocessing on both sides (800x600 frame letterboxed to 480x640). 200-frame profile set for parity and timing, 36 SB sequences for sequence parity (one scenario, not independent). Thresholds fixed beforehand (trt_parity.md, trt_sequence_parity.md): parity matched/IoU/corr >=0.95, equal-count >=0.95, score diff <0.05; 'equivalent' = trigger lateness mean within +/-1 m, sd <2 m, retention >=0.95. Lateness = PyTorch first-trigger distance (3 hits, conf 0.3) minus engine's, metres.

| model | matched (CI) | IoU | corr | parity | trigger lateness m | retention | seq equiv | PyTorch ms | TRT FP16 ms | speedup |
|---|---|---|---|---|---|---|---|---|---|---|
| yolo26n | 1.000 (1.000-1.000) | 0.996 | 0.9998 | PASS | 0.00 +/- 0.00 (n=35) | 1.00 | yes | 3.74 | 1.63 | 2.29x |
| yolo26s | 1.000 (1.000-1.000) | 0.996 | 0.9998 | PASS | -1.26 +/- 5.90 (n=36) | 1.00 | no | 3.97 | 2.13 | 1.87x |
| yolo26m | 1.000 (1.000-1.000) | 0.995 | 0.9999 | PASS | 0.00 +/- 0.00 (n=36) | 1.00 | yes | 5.64 | 2.62 | 2.15x |
| yolo26l | 1.000 (1.000-1.000) | 0.997 | 0.9998 | PASS | -0.52 +/- 2.13 (n=36) | 1.00 | no | 7.01 | 3.10 | 2.26x |
| yolo26x | 1.000 (1.000-1.000) | 0.982 | 0.9999 | PASS | -0.05 +/- 0.27 (n=36) | 1.00 | yes | 10.74 | 4.42 | 2.43x |
| yolo11n | 1.000 (1.000-1.000) | 0.998 | 0.9999 | PASS | 0.05 +/- 0.62 (n=36) | 1.00 | yes | 3.50 | 1.80 | 1.94x |
| yolo11m | 1.000 (1.000-1.000) | 0.995 | 0.9998 | PASS | -0.05 +/- 0.29 (n=35) | 1.00 | yes | 5.57 | 2.59 | 2.15x |
| yolo11l | 1.000 (1.000-1.000) | 0.996 | 0.9997 | PASS | -0.04 +/- 0.57 (n=35) | 1.00 | yes | 7.07 | 3.10 | 2.29x |
| yolo11x | 1.000 (1.000-1.000) | 0.993 | 0.9998 | PASS | 0.05 +/- 0.28 (n=36) | 1.00 | yes | 10.57 | 4.26 | 2.48x |
| yolov8s | 1.000 (1.000-1.000) | 0.995 | 0.9999 | PASS | -0.70 +/- 4.22 (n=36) | 1.00 | no | 3.38 | 1.95 | 1.73x |
| yolov8x | 1.000 (1.000-1.000) | 0.997 | 0.9999 | PASS | -1.08 +/- 6.76 (n=36) | 1.00 | no | 11.15 | 4.71 | 2.37x |

## Larger-object frames: SA cloud frames (675 frames, 5 runs), yolo26 FP16 rect vs PyTorch

| model | detections PT>TRT | matched (CI) | IoU | corr | count agreement | parity |
|---|---|---|---|---|---|---|
| yolo26n_trtr | 19>19 | 1.000 (1.000-1.000) | 0.998 | 0.9998 | 1.000 | PASS |
| yolo26s_trtr | 57>55 | 0.965 (0.909-1.000) | 0.998 | 0.9999 | 0.997 | PASS |
| yolo26m_trtr | 59>59 | 1.000 (1.000-1.000) | 0.998 | 0.9998 | 1.000 | PASS |
| yolo26l_trtr | 84>83 | 0.988 (0.960-1.000) | 0.998 | 0.9997 | 0.999 | PASS |
| yolo26x_trtr | 90>90 | 1.000 (1.000-1.000) | 0.985 | 0.9999 | 1.000 | PASS |

## Baked YOLOE (no text encoder) rect FP16 engine vs prompted PyTorch, 200 frames

| model | detections PT>TRT | matched (CI) | IoU | corr | parity | PyTorch ms (prompted) | baked TRT ms |
|---|---|---|---|---|---|---|---|
| yoloe26n_baked_trtr | 51>51 | 1.000 (1.000-1.000) | 0.996 | 0.9997 | PASS | 4.46 | 1.69 |
| yoloe26s_baked_trtr | 78>78 | 1.000 (1.000-1.000) | 0.980 | 0.9998 | PASS | 4.82 | 2.00 |
| yoloe26m_baked_trtr | 76>76 | 1.000 (1.000-1.000) | 0.979 | 0.9998 | PASS | 7.09 | 2.76 |
| yoloe26l_baked_trtr | 78>78 | 1.000 (1.000-1.000) | 0.980 | 0.9997 | PASS | 8.44 | 3.23 |
| yoloe26x_baked_trtr | 67>67 | 1.000 (1.000-1.000) | 0.998 | 0.9998 | PASS | 13.35 | 4.90 |

## Still square-based or superseded (data kept, tagged in the CSVs)

- Prompted yoloe26 n..x, yolov8 s/m/l-worldv2 TRT FP16 rows (parity, sequence parity, timing): square engines vs PyTorch rect; not redone (baked YOLOE replaces yoloe; worldv2 needs a baked vocab for a rect export and was not redone).
- Square-engine yolo26, R0 (yolo11, yolov8) rows in trt_parity.csv, seq_parity.csv, profile_det.csv: superseded by this file.
- Not affected: RF-DETR TRT (square on both paths, parity PASS), Grounding DINO and OV-DEIM (PyTorch only; TRT failed for other reasons).
- SA parity covers yolo26 only; no sequence parity on SA/SC frames; no false-alarm rates (no negative frames).
