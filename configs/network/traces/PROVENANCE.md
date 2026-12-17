# Delay trace provenance

Source: RTT probe logs from the Ch3 experiments, host lambda-vector,
the lab energy-monitoring directory. Probe rows with `size_bytes == 20480`
only, in file order. One RTT (ms) per line. Derived by `analysis/make_traces.py`.
Files are not modified by hand.

| trace | source file | source md5 | n | p10 | p50 | p90 | p99 | max (ms) |
|---|---|---|---|---|---|---|---|---|
| wifi.txt | rtt_log.csv (2025-04-10 to 04-12, 48 h, probe every ~5 s) | c2b2fd317abe1003136caafe23b00a78 | 31737 | 19.0 | 20.67 | 24.37 | 39.82 | 326.65 |
| 5g.txt | rtt_log_5G_normalized.csv | 56abce0c5e948cd44db0f7c85971fb4f | 1987 | 23.33 | 29.13 | 54.04 | 279.59 | 1040.32 |
| public_cloud.txt | rtt_log_5G.csv (raw, 2025-04-20, 8 h, probe every ~13 s) | 2f3749247353534f5142853c4179f70e | 1987 | 81.22 | 120.92 | 186.48 | 381.77 | 1040.32 |
| wired_lan.txt | ping log, edge_a6000 to device_device_b, 2026-12-16, 100 ms spacing, measured directly (not a quantile map) | 914e08e1262711f67ffebe1c02b0ba15 | 250 | 0.59 | 0.61 | 0.63 | 0.70 | 0.71 |

## Notes

- `rtt_log_5G_normalized.csv` was produced from `rtt_log_5G.csv` by
  `normalize-5g.py` (md5 cfa686ca62baa211181fe5dabf07550b): a piecewise-linear
  quantile map of the 20480-byte RTTs so that min and max stay and
  p10/p50/p90 become 22/29/54 ms. The max stays at 1040 ms. The written file has
  p10 23.3, p50 29.1, p90 54.0.
- The WiFi file is the raw probe data. The normalizer's identity pass for WiFi
  did not change values.
- Target host and region of the probes are not recorded in the logs. The
  "AWS us-west-2-lax-1a" origin is not verified by these files.
- The traces hold RTT. `runners/netdelay.py` delays each direction by RTT/2.
- Trace format matches NetWaggle `kind: trace` (one delay in ms per line,
  cycled), so the same files can be used by NetWaggle `mode: delay`.
