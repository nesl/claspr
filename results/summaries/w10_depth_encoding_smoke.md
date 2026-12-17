# Depth encoding comparison on smoke frames

Frames: one smoke each of Class A (cloud yolo11x, rep 1, 50 frames every 2nd sent frame, target 138 to 40 m) and Class C (dd, none network, real Orin detector, rep 1, 47 frames every 4th tick, gap 26 to 33 m). float32 metres, `.npy`, with `gt.csv` and a sha256 manifest, on SSD `depth_frames/{A,C}` (this is the same data; no frames are in git). Script `analysis/depth_encoding.py`; ref = 16-bit PNG over 1000 m (current, 15 mm step).

Options: a = clip 150 m, 16-bit PNG (2.3 mm step); b = a, subsampled 2x (every 2nd pixel, ROI scaled); c = 8-bit PNG at 150 m (0.59 m step). PNG level 1 as in the pipeline. Estimate = median depth in the target ROI (A: central 20% of the ground-truth box, as the server does with a detection; C: 30x10 px patch on the leader rear face placed from the ground-truth bumper gap). Error vs ref is the encoding effect; error vs GT includes the ROI and GT model (A: surface ray distance times cosine to the axis; C: from bumper gap and camera geometry), so the reference itself is 0.14 m (A) and 0.21 m (C) off GT.

Class A (n=50 frames; n=32 where the reference is within 3 m of GT; the other 18 are far frames where a nearer object hides the target in the depth image)

| option | PNG kB | est-ref rms, visible (max abs) m | est-GT mean / sd / rms, visible m |
|---|---|---|---|
| ref 16-bit / 1000 m | 274.0 | 0 | +0.141 / 0.059 / 0.152 |
| a 16-bit / 150 m | 347.1 | 0.0040 (0.0069) | +0.140 / 0.059 / 0.152 |
| b a + 2x subsample | 111.8 | 16.9 (44.6) | -7.858 / 14.934 / 16.875 |
| c 8-bit / 150 m | 111.9 | 0.169 (0.288) | +0.154 / 0.159 / 0.221 |

b by GT range (visible): rms 0.069 m for GT < 70 m (n=15), 23.2 m for GT >= 70 m (n=17), because the box is 6 to 10 px wide and the central window can land on the background after subsampling.

Class C (n=47, all visible)

| option | PNG kB | est-ref rms (max abs) m | est-GT mean / sd / rms m |
|---|---|---|---|
| ref 16-bit / 1000 m | 158.5 | 0 | +0.211 / 0.023 / 0.212 |
| a 16-bit / 150 m | 195.9 | 0.0043 (0.0076) | +0.210 / 0.024 / 0.212 |
| b a + 2x subsample | 62.5 | 0.0265 (0.163) | +0.218 / 0.037 / 0.221 |
| c 8-bit / 150 m | 56.0 | 0.173 (0.279) | +0.193 / 0.174 / 0.260 |

Reading (the noise criterion is not fixed by the user; this is my reading, PROVISIONAL)
- a is lossless in effect (error under 8 mm) but its PNG is 27% larger than the current one, so it saves nothing.
- c is the smallest in both classes (about 0.4x of the current size in A, 0.35x in C) with an error of 0.17 m rms (max 0.29 m) against the reference. That matches the analytic 8-bit rounding (rms 0.17 m) and is above the 1.5 cm of the current encoding. Whether it is "within current noise" depends on the criterion: against GT, c adds 0.07 m (A) and 0.05 m (C) of rms to the reference's own 0.15 to 0.21 m, but its sd against GT is 2.7x (A) and 7x (C) the reference's. The effect on Class A speed MAE and Class C gap error is not measured here (needs a run with c applied).
- b is the same size as c in A and in C but unusable for small far targets in A.
- Limits: one run per class, 32 usable A frames, one target size; ROI and GT models are mine, not the runners' detectors.
