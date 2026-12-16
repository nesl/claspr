# Per-frame hit rate vs distance, yolo11x@edge vs yolo11m@Orin (SD sweep frames)

Hypothesis (user): in the SD sweep the Orin choice yolo11m triggers later than yolo11x@edge because its per-frame hit rate at range is lower.

Evidence used: the per-tick logs of the SD episodes themselves (the sweep saved no images or per-frame detections, but ticks.csv has, for every served frame, the ROI hit flag `hazard_hit`, the rung and placement, the true obstacle bumper gap and the time; events.json has the trigger). Sources: sweep_1215_145954 plus the two near-critical batches (192 episodes with a usable reveal). The hit flag is a vehicle/person detection with conf > 0.3 and box centre in the ROI x 300 to 500 px; after the leader is gone the obstacle is the only such object, so a hit is a true hit. There is no IoU test against a projected GT box (SD episodes do not log one); the profiling protocol (IoU >= 0.3, 248 frames of the profiling clip) is the stricter version: its whole-range det_rate_visible is 0.17 for yolo11m (A6000) and yolo11m_trt (Orin), 0.20 for yolo11x and 0.41 for yoloworld, i.e. no meaningful difference between yolo11m and yolo11x over the whole range.

Method: after the obstacle appears at the reveal gap, the first served frame was captured before the spawn (0 hits in all 192 episodes) and is dropped. The hit hazard of a frame = hits / frames still without a hit (conditioning on the trigger having fired would bias the rung that triggers first). The trigger (k=2, rate-aware window) fires on the frame after the first hit if that one is also a hit, so lag = (frames to first hit + 1) x result interval.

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


Figure: sd_hitrate.png (hit hazard vs obstacle distance, per choice).

## Verdict: partly supported, and the hit rate is not the main cause

- Per-frame hit hazard at 40 to 60 m: yolo11m@Orin 0.54 on the first frame that can show the obstacle against 0.68 for yolo11x@edge (0.88 for yoloworld@edge); second frame 0.77 against 0.92. The direction agrees with the hypothesis, but the Wilson intervals overlap and Fisher's exact test on the first frame gives p = 0.13 (n = 102 vs 38 episodes): not separable at this n. Binned by distance the two are within noise (0.55 to 0.66 vs 0.68 to 0.88 over 30 to 60 m).
- Frames to first hit: 1.59 (Orin) against 1.34 (yolo11x@edge), a gap of 0.25 frames, about 0.03 to 0.04 s or 0.8 m at 24 m/s.
- The larger part of the lag gap is the result interval: 0.156 s per frame on the Orin path against 0.115 s for yolo11x@edge (the Orin runs are slower per served frame, not only per model call), which multiplies the (frames to first hit + 1) frames the k=2 trigger needs: predicted lag 0.40 s against 0.27 s (measured time to brake 0.34 s against 0.275 s). Of the predicted 0.13 s gap about three quarters is the interval and one quarter the extra frame to the first hit.
- Mean trigger distance 41.3 m (Orin) against 43.9 m (yolo11x@edge), 2.6 m later, consistent with the sweep (always_edge fewer collisions than the Orin-based choices at 50 m).
- So the observation "the Orin trigger is later" is real; "because of a lower per-frame hit rate" is only a small, statistically unresolved contributor, and the dominant contributor is the slower frame interval on the Orin path. n too small to separate the hit-rate part; the interval part is clear (0.156 vs 0.115 s, medians per episode over 102 and 38 episodes).
