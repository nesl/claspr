# Depth variant live check results (rule: w10_depth_variant_rule.md)

Verdicts below are from the first rule (difference below the reference sd), which failed every variant. Under the provisional 10% rule on the same runs: Class A 8bit150 PASS (first detection 2.80 vs margin 5.71 m; speed MAE 0.024 vs 0.034 m/s); Class C 16bit150_half PASS (gap error 0.19 vs 0.35 m); Class C 8bit150 FAIL (0.43 vs 0.35 m).

Reference 16bit1000, seeds 1001-1003, n=3. Class A cloud YOLO11x, Class C dd none network, 20 s, real Orin. Runs on flash 2026-12-17.

```
Class A 8bit150
first_detection_m: ref 57.0774 (sd 2.6197, n=3)  variant 59.8750 (sd 1.6660, n=3)  |diff| 2.7976  FAIL
speed_mae_mps: ref 0.3353 (sd 0.0241, n=3)  variant 0.3111 (sd 0.1397, n=3)  |diff| 0.0242  FAIL
overall: FAIL

C 16bit150_half
gap_err_rms_m: ref 3.4605 (sd 0.0339, n=3)  variant 3.6538 (sd 0.2984, n=3)  |diff| 0.1933  FAIL
perception_abs_mean_m (info): ref 2.3409 (sd 0.0069, n=3)  variant 2.3834 (sd 0.0850, n=3)  |diff| 0.0425  info
overall: FAIL
C 8bit150
gap_err_rms_m: ref 3.4605 (sd 0.0339, n=3)  variant 3.8914 (sd 0.2041, n=3)  |diff| 0.4309  FAIL
perception_abs_mean_m (info): ref 2.3409 (sd 0.0069, n=3)  variant 2.5769 (sd 0.1898, n=3)  |diff| 0.2360  info
overall: FAIL
```
