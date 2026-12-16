# VLA track per-cell table (medians over reps; gaps are bumper gaps in m)

SB/SB_long: stop gap = bumper gap at standstill, first-brake gap = bumper gap at the first sustained brake (0.3 s), far = more than 50 m (not an obstacle response), collided = hit the obstacle, other = hit something else, artefact = take-over transient flag (yaw excursion > 25 deg in 3 s or crash within 8 s of the speed force). Plan age is measured before compensation.

| scenario | mph | placement | net | variant | n | stop gap | first-brake gap | stops far | brakes far | collided obst. | collided other | takeover artefact | plan age p50 | plan age p90 | server ms p50 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SB | 40.0 | cloud | 5g | run | 3 | 141.1 | 147.1 | 3 | 3 | 0 | 0 | 3 | 190.4 | 255.9 | 47.2 |
| SB | 40.0 | cloud | wifi | run | 3 | 143.5 | 143.3 | 3 | 3 | 0 | 0 | 3 | 137.4 | 168.9 | 46.7 |
| SB | 40.0 | edge | none | run | 3 | 144.1 | 145.9 | 3 | 3 | 0 | 0 | 1 | 120.8 | 129.6 | 46.5 |
| SB | 40.0 | orin | none | run | 3 | -180.6 | -20.3 | 0 | 0 | 0 | 2 | 3 | 305.7 | 382.1 | 180.7 |
| SB | 60.0 | cloud | 5g | run | 3 | 131.8 | 195.7 | 3 | 3 | 0 | 1 | 3 | 185.2 | 254.6 | 46.9 |
| SB | 60.0 | cloud | wifi | run | 3 | 146.1 | 195.2 | 3 | 3 | 0 | 0 | 3 | 143.2 | 160.9 | 46.6 |
| SB | 60.0 | edge | none | run | 3 | 145.0 | 198.4 | 3 | 3 | 0 | 0 | 3 | 116.1 | 126.3 | 46.8 |
| SB | 60.0 | orin | none | run | 3 | -11.0 | 189.7 | 0 | 3 | 0 | 3 | 3 | 303.1 | 400.0 | 182.6 |
| SB | 40.0 | edge | none | rawstale | 1 | 142.0 | 142.1 | 1 | 1 | 0 | 0 | 1 | 84.7 | 132.9 | 46.8 |
| SB | 60.0 | edge | none | rawstale | 1 | 144.5 | 197.4 | 1 | 1 | 0 | 0 | 1 | 103.6 | 109.8 | 46.7 |
| SB_long | 36.0 | cloud | 5g | run | 3 | 127.1 | 127.1 | 2 | 2 | 0 | 3 | 3 | 155.6 | 253.3 | 46.9 |
| SB_long | 36.0 | cloud | wifi | run | 3 | 37.0 | 37.0 | 0 | 0 | 0 | 2 | 2 | 130.8 | 178.8 | 46.5 |
| SB_long | 36.0 | edge | none | run | 3 | 0.2 | 8.0 | 0 | 0 | 1 | 0 | 1 | 110.6 | 125.5 | 46.5 |
| SB_long | 36.0 | orin | none | run | 3 | -325.9 | -325.9 | 0 | 0 | 0 | 2 | 3 | 315.1 | 372.5 | 179.5 |
| SB_long | 40.0 | cloud | 5g | run | 3 | - | - | 0 | 0 | 0 | 3 | 3 | 171.5 | 270.6 | 47.0 |
| SB_long | 40.0 | cloud | wifi | run | 3 | 68.3 | 35.7 | 1 | 1 | 1 | 2 | 3 | 148.4 | 153.6 | 46.5 |
| SB_long | 40.0 | edge | none | run | 3 | -0.4 | 10.7 | 0 | 0 | 1 | 1 | 1 | 101.4 | 105.5 | 46.8 |
| SB_long | 40.0 | orin | none | run | 3 | -357.6 | -339.9 | 0 | 0 | 0 | 1 | 3 | 287.4 | 379.2 | 179.4 |
| SB_long | 60.0 | cloud | 5g | run | 3 | -164.6 | 365.9 | 0 | 3 | 0 | 3 | 3 | 181.9 | 244.0 | 47.5 |
| SB_long | 60.0 | cloud | wifi | run | 3 | 34.6 | 370.4 | 1 | 3 | 1 | 3 | 3 | 143.7 | 150.1 | 46.6 |
| SB_long | 60.0 | edge | none | run | 3 | 29.4 | 373.3 | 0 | 3 | 0 | 1 | 3 | 110.8 | 114.4 | 47.2 |
| SB_long | 60.0 | orin | none | run | 3 | 82.0 | 365.0 | 3 | 3 | 0 | 3 | 3 | 288.7 | 372.2 | 179.3 |
| SB_long | 36.0 | edge | none | rawstale | 1 | - | - | 0 | 0 | 1 | 1 | 0 | 114.1 | 118.1 | 46.5 |
| SB_long | 40.0 | edge | none | rawstale | 1 | 2.3 | 8.8 | 0 | 0 | 0 | 0 | 0 | 110.9 | 114.7 | 46.7 |
| SB_long | 60.0 | edge | none | rawstale | 1 | 88.6 | 374.9 | 1 | 1 | 0 | 1 | 0 | 95.5 | 145.0 | 46.8 |
| SB_long | own | cloud | 5g | own-drive | 3 | 6.3 | 6.3 | 1 | 1 | 0 | 3 | 0 | 192.0 | 450.9 | 49.5 |
| SB_long | own | cloud | wifi | own-drive | 3 | -0.4 | 3.7 | 0 | 0 | 1 | 1 | 0 | 148.5 | 163.5 | 46.7 |
| SB_long | own | edge | none | own-drive-rawstale | 2 | - | 4.7 | 0 | 0 | 0 | 0 | 0 | 220.2 | 347.2 | 49.6 |
| SB_long | own | edge | none | own-drive | 3 | 0.0 | 6.8 | 0 | 0 | 1 | 0 | 0 | 115.3 | 123.6 | 46.2 |
| SB_long | own | orin | none | own-drive | 3 | -213.2 | -310.6 | 0 | 0 | 0 | 1 | 0 | 317.1 | 373.4 | 177.2 |

## SC_stress

| placement | net | variant | n | gap RMS (m) | min bumper gap (m) | collisions | min TTC (s) | ego speed mean | plan age p50 | plan age p90 |
|---|---|---|---|---|---|---|---|---|---|---|
| cloud | 5g | run | 3 | 60.5 | 10.4 | 1 | 4.25 | 2.9 | 151.4 | 251.3 |
| cloud | wifi | run | 3 | 41.1 | 10.5 | 0 | 4.26 | 2.4 | 149.1 | 152.1 |
| edge | none | rawstale | 1 | 93.6 | 13.1 | 0 | 3.91 | 2.0 | 100.4 | 106.0 |
| edge | none | run | 3 | 14.7 | 1.8 | 1 | 0.37 | 6.7 | 100.4 | 109.5 |
| orin | none | run | 3 | 48.4 | 3.0 | 1 | 14.24 | 0.7 | 300.6 | 399.5 |
