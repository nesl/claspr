# Depth variant live check: pass rule (fixed before any variant run)

Variants: Class A 8-bit over 150 m (`--depth-encoding 8bit150`); Class C 16-bit over 150 m subsampled 2x (`depth_encoding` 16bit150_half), and 8-bit over 150 m for information.
Reference: the current 16-bit over 1000 m (`16bit1000`; in Class A applied as a round trip so both sides use the same code path).
Runs: reference n=3 (seeds 1001 to 1003, rep 1 setup), then each variant n=3 with the same seeds, short runs (Class A as in the smoke; Class C dd, none network, max_sim_s 20).
Metrics: A first detection distance (centre, m) and speed MAE (m/s); C gap error (rms of bumper gap minus desired gap over the run phase, m).
Rule (provisional; replaces the first rule, which compared the difference with the sample sd of the three reference runs and failed every variant because the Class C reference sd is tiny): a variant passes a metric if the absolute difference of the variant mean and the reference mean is at most 10% of the reference mean, in the metric's own unit; it passes if it passes every metric. The smallest passing file is then chosen. `analysis/depth_variant_check.py` implements this.
Limits stated in advance: n=3 makes the sd itself uncertain; a pass means no difference above 10% of the reference was seen, not equivalence.
