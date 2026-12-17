# Base RTT, edge_a6000 to device Orins (ping only)

200 ICMP echoes at 0.2 s spacing, 2026-12-16. The device_b row is the first pass (both hosts concurrently); the device_a row is a rerun in a quiet period the same day, run alongside the wired-LAN trace capture.

| link | samples | loss | p50 ms | p99 ms | max ms |
|---|---|---|---|---|---|
| edge_a6000 - device_device_b | 200 | 0% | 0.60 | 0.73 | 0.82 |
| edge_a6000 - device_device_a | 200 | 0% | 0.66 | 0.76 | 0.78 |

An earlier sequential 200-sample pass on device_a measured avg 16.4 ms and max 1034 ms (one stall, 5 packets in flight), and on device_b avg 0.75 ms and max 0.97 ms. The device_a link is not stable enough to be treated as a fixed 1.7 ms baseline.

The first device_a pass measured p50 1.15 ms, p99 1.35 ms and max 1.62 ms; the rerun measured 0.66, 0.76 and 0.78 ms (min 0.13 ms), with no stall. Both orin links are about 1 ms or less when quiet. Raw logs are kept in the shared data directory, not in the repository.
