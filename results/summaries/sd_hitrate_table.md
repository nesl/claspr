Frame 0 after the reveal (captured before the spawn): 0 hits in 192 episodes.

Hit hazard by served-frame index after the reveal (frame 1 = first frame that can show the obstacle; hits / frames still without a hit, Wilson 95%):

| choice | frame 1 | frame 2 | frame 3 | frame 4 | frame 5+ | P(next frame hit given a hit) |
|---|---|---|---|---|---|---|
| yolo11m@device_orin | 0.54 (55/102, 0.44-0.63) | 0.77 (36/47, 0.63-0.86) | 0.82 (9/11, 0.52-0.95) | 1.00 (2/2, 0.34-1.00) | - | 0.97 (99/102, 0.92-0.99) |
| yolo11x@edge_a6000 | 0.68 (26/38, 0.53-0.81) | 0.92 (11/12, 0.65-0.99) | 1.00 (1/1, 0.21-1.00) | - | - | 0.95 (36/38, 0.83-0.99) |
| yoloworld@edge_a6000 | 0.88 (46/52, 0.77-0.95) | 1.00 (6/6, 0.61-1.00) | - | - | - | 1.00 (51/51, 0.93-1.00) |

Hit hazard by obstacle distance (bumper gap at the frame):

| choice | 0-20 m | 20-30 m | 30-40 m | 40-50 m | 50-60 m | 60-80 m |
|---|---|---|---|---|---|---|
| yolo11m@device_orin | - | - | 0.55 (21/38, 0.40-0.70) | 0.66 (58/88, 0.56-0.75) | 0.64 (23/36, 0.48-0.78) | - |
| yolo11x@edge_a6000 | - | - | 0.88 (7/8, 0.53-0.98) | 0.75 (18/24, 0.55-0.88) | 0.68 (13/19, 0.46-0.85) | - |
| yoloworld@edge_a6000 | - | - | 1.00 (7/7, 0.65-1.00) | 0.73 (16/22, 0.52-0.87) | 1.00 (29/29, 0.88-1.00) | - |

| choice | episodes | mean first-hit distance m | mean frames to first hit | mean trigger distance m | first-hit minus trigger m | median frame interval s |
|---|---|---|---|---|---|---|
| yolo11m@device_orin | 102 | 44.8 | 1.59 | 41.3 | 3.5 | 0.156 |
| yolo11x@edge_a6000 | 38 | 46.7 | 1.34 | 43.9 | 2.7 | 0.115 |
| yoloworld@edge_a6000 | 52 | 48.6 | 1.12 | 45.5 | 3.2 | 0.143 |

Decomposition of the reveal-to-trigger time (mean over episodes): lag = (frames to first hit + 1) x frame interval

| choice | frames to first hit f | interval I s | (f+1) x I s | measured time to brake s |
|---|---|---|---|---|
| yolo11m@device_orin | 1.59 | 0.156 | 0.403 | 0.340 (n=120) |
| yolo11x@edge_a6000 | 1.34 | 0.115 | 0.270 | 0.275 (n=40) |
| yoloworld@edge_a6000 | 1.12 | 0.143 | 0.303 | 0.300 (n=40) |

Frame-1 hit hazard, yolo11m@Orin 55/102 vs yolo11x@edge 26/38: Fisher exact p = 0.13.
