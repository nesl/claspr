# Stage-1 screen (Class B, send_policy latest_only, 10 fps, warm-up 10, audi.tt)

Device = YOLO11m with Orin server-time padding (emulated), no network. Cloud = YOLO11x on the A6000, network none / wifi / 5g (trace replay, RTT/2 per direction). Cells are mean (sd) over reps. Distances are camera-frame ego y minus obstacle y (m); gaps are bumper-to-bumper. Unsafe stop = collided or stop bumper gap < 5 m. Collisions are footprint-overlap or sensor events (obstacle physics off).

## Obstacle: car

| speed | tier | net | n | first det (m) | brake rx (m) | stop (m) | det to brake (s) | TTC at brake (s) | v at first det (mph) | e2e p50 (ms) | e2e p90 (ms) | queue p90 (ms) | dropped | sent | collision rate | unsafe stop rate | min gap (m) | 1-way delay mean/p90 up (ms) | 1-way delay mean/p90 down (ms) | sim/wall | failed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 20 | device | none | 5 | 93.8 (1.2) | 89.9 (1.1) | 85.9 (1.3) | 0.5 (0.0) | 10.5 (0.1) | 18.5 (0.0) | 72.6 (0.3) | 76.1 (0.4) | 0.5 (0.0) | 66.4 (1.5) | 120.2 (0.8) | 0.00 | 0.00 | 82.7 (1.3) | - | - | 1.000 (0.000) | 0 |
| 20 | cloud | 5g | 5 | 102.5 (2.6) | 98.9 (2.5) | 94.8 (2.3) | 0.4 (0.0) | 11.6 (0.3) | 18.5 (0.0) | 67.3 (3.0) | 114.9 (27.4) | 1.5 (0.3) | 68.6 (7.6) | 107.4 (9.1) | 0.00 | 0.00 | 91.6 (2.3) | 20.5 / 28.6 | 29.2 / 52.7 | 1.000 (0.000) | 0 |
| 20 | cloud | none | 5 | 100.9 (3.1) | 98.3 (2.9) | 94.3 (3.0) | 0.3 (0.0) | 11.5 (0.4) | 18.5 (0.0) | 30.6 (0.1) | 33.2 (1.0) | 0.5 (0.0) | 16.8 (0.4) | 159.8 (3.8) | 0.00 | 0.00 | 91.1 (3.0) | - | - | 1.000 (0.000) | 0 |
| 20 | cloud | wifi | 5 | 104.9 (4.9) | 101.4 (4.9) | 97.3 (4.9) | 0.4 (0.0) | 11.9 (0.6) | 18.5 (0.0) | 53.2 (0.7) | 58.8 (1.7) | 1.2 (0.1) | 45.0 (0.7) | 128.4 (5.7) | 0.00 | 0.00 | 94.1 (4.9) | 11.3 / 13.0 | 10.8 / 12.2 | 1.000 (0.000) | 0 |
| 40 | device | none | 5 | 91.8 (4.4) | 83.9 (4.1) | 65.8 (4.9) | 0.5 (0.0) | 4.7 (0.3) | 38.3 (0.7) | 72.8 (0.3) | 76.9 (1.5) | 0.6 (0.0) | 59.0 (1.2) | 66.2 (1.1) | 0.00 | 0.00 | 62.6 (4.9) | - | - | 1.000 (0.000) | 0 |
| 40 | cloud | 5g | 5 | 103.6 (1.8) | 95.5 (2.5) | 77.8 (2.5) | 0.5 (0.0) | 5.5 (0.1) | 37.8 (0.0) | 69.0 (2.9) | 131.9 (54.7) | 1.4 (0.4) | 61.8 (5.8) | 58.2 (5.0) | 0.00 | 0.00 | 74.7 (2.5) | 21.5 / 29.4 | 32.7 / 68.5 | 1.000 (0.000) | 0 |
| 40 | cloud | none | 5 | 99.3 (1.7) | 92.9 (1.7) | 75.1 (2.1) | 0.4 (0.0) | 5.3 (0.2) | 38.1 (0.7) | 31.9 (0.4) | 36.3 (0.3) | 0.6 (0.1) | 31.2 (2.2) | 89.6 (1.8) | 0.00 | 0.00 | 71.9 (2.1) | - | - | 1.000 (0.001) | 0 |
| 40 | cloud | wifi | 5 | 97.1 (1.7) | 89.8 (2.2) | 71.8 (2.3) | 0.4 (0.0) | 5.1 (0.1) | 38.0 (0.7) | 55.0 (1.1) | 60.2 (1.5) | 1.9 (0.4) | 47.8 (0.8) | 74.4 (1.1) | 0.00 | 0.00 | 68.7 (2.3) | 11.1 / 12.9 | 10.8 / 12.0 | 1.000 (0.000) | 0 |
| 60 | device | none | 5 | 88.3 (3.2) | 76.5 (2.8) | 34.2 (2.7) | 0.4 (0.0) | 2.9 (0.1) | 57.8 (0.0) | 72.7 (0.3) | 77.7 (1.1) | 0.5 (0.1) | 62.4 (0.5) | 53.2 (1.1) | 0.00 | 0.00 | 31.0 (2.7) | - | - | 1.000 (0.000) | 0 |
| 60 | cloud | 5g | 5 | 86.5 (19.9) | 74.2 (19.5) | 33.0 (17.1) | 0.5 (0.1) | 2.8 (0.8) | 57.8 (0.0) | 66.6 (2.8) | 135.4 (52.5) | 1.4 (0.7) | 65.0 (4.2) | 49.8 (2.7) | 0.20 | 0.20 | 29.8 (17.3) | 21.8 / 32.2 | 33.7 / 71.2 | 1.000 (0.000) | 0 |
| 60 | cloud | none | 5 | 96.3 (4.7) | 88.3 (4.6) | 45.9 (4.7) | 0.3 (0.0) | 3.3 (0.2) | 57.8 (0.0) | 30.2 (0.3) | 31.8 (0.4) | 0.6 (0.3) | 39.0 (0.0) | 71.8 (1.6) | 0.00 | 0.00 | 42.8 (4.7) | - | - | 1.000 (0.000) | 0 |
| 60 | cloud | wifi | 5 | 94.3 (3.9) | 83.5 (3.2) | 41.1 (3.3) | 0.4 (0.0) | 3.1 (0.1) | 57.8 (0.0) | 52.8 (1.0) | 57.0 (1.8) | 1.8 (0.6) | 52.6 (0.5) | 60.2 (1.5) | 0.00 | 0.00 | 38.0 (3.3) | 11.1 / 12.9 | 10.8 / 12.1 | 1.000 (0.000) | 0 |

## Obstacle: person

| speed | tier | net | n | first det (m) | brake rx (m) | stop (m) | det to brake (s) | TTC at brake (s) | v at first det (mph) | e2e p50 (ms) | e2e p90 (ms) | queue p90 (ms) | dropped | sent | collision rate | unsafe stop rate | min gap (m) | 1-way delay mean/p90 up (ms) | 1-way delay mean/p90 down (ms) | sim/wall | failed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 20 | device | none | 5 | 25.4 (2.5) | 21.6 (2.3) | 17.3 (2.3) | 0.5 (0.0) | 2.4 (0.3) | 18.4 (0.0) | 72.4 (0.2) | 76.2 (0.7) | 0.4 (0.0) | 89.0 (1.4) | 181.2 (1.8) | 0.00 | 0.00 | 15.0 (2.3) | - | - | 1.000 (0.000) | 0 |
| 20 | cloud | 5g | 5 | 22.7 (6.1) | 19.2 (6.2) | 14.9 (6.2) | 0.4 (0.0) | 2.1 (0.8) | 18.4 (0.0) | 65.8 (1.5) | 112.9 (16.1) | 1.6 (0.5) | 97.8 (8.3) | 175.4 (8.6) | 0.00 | 0.20 | 12.6 (6.2) | 20.6 / 28.7 | 28.0 / 42.6 | 1.000 (0.000) | 0 |
| 20 | cloud | none | 5 | 27.3 (3.3) | 24.6 (3.2) | 20.4 (3.3) | 0.3 (0.0) | 2.7 (0.4) | 18.4 (0.0) | 30.1 (0.1) | 31.1 (0.1) | 0.4 (0.0) | 17.8 (0.4) | 248.4 (3.9) | 0.00 | 0.00 | 18.1 (3.3) | - | - | 1.000 (0.000) | 0 |
| 20 | cloud | wifi | 5 | 26.0 (3.8) | 22.8 (3.8) | 18.5 (3.8) | 0.4 (0.0) | 2.5 (0.5) | 18.4 (0.0) | 52.4 (0.4) | 57.0 (0.9) | 1.8 (0.7) | 57.8 (0.8) | 210.4 (3.9) | 0.00 | 0.00 | 16.2 (3.8) | 11.1 / 12.8 | 10.7 / 12.1 | 1.000 (0.000) | 0 |
| 40 | device | none | 5 | 24.4 (3.3) | 16.8 (3.4) | -0.7 (3.2) | 0.4 (0.0) | 0.9 (0.2) | 37.8 (0.0) | 72.6 (0.3) | 76.0 (0.5) | 0.4 (0.1) | 67.6 (1.1) | 98.4 (1.3) | 0.80 | 1.00 | -3.0 (3.2) | - | - | 1.000 (0.000) | 0 |
| 40 | cloud | 5g | 5 | 22.2 (2.9) | 15.0 (2.7) | -2.6 (2.9) | 0.4 (0.0) | 0.8 (0.2) | 37.8 (0.1) | 66.7 (3.3) | 116.9 (27.7) | 1.4 (0.5) | 73.4 (6.7) | 94.2 (7.8) | 1.00 | 1.00 | -4.8 (2.9) | 20.9 / 28.6 | 29.7 / 54.3 | 1.000 (0.000) | 0 |
| 40 | cloud | none | 5 | 24.1 (1.9) | 19.0 (2.0) | 1.3 (1.7) | 0.3 (0.0) | 1.0 (0.1) | 37.8 (0.1) | 30.0 (0.1) | 31.1 (0.3) | 0.4 (0.0) | 27.8 (1.1) | 137.4 (1.5) | 0.80 | 1.00 | -1.0 (1.7) | - | - | 1.000 (0.000) | 0 |
| 40 | cloud | wifi | 5 | 22.4 (4.7) | 15.9 (4.6) | -1.7 (4.7) | 0.4 (0.0) | 0.8 (0.3) | 37.8 (0.1) | 52.7 (0.8) | 57.0 (1.5) | 1.2 (0.1) | 51.6 (2.2) | 115.2 (2.2) | 0.80 | 1.00 | -4.0 (4.7) | 11.3 / 12.9 | 10.8 / 12.2 | 1.000 (0.000) | 0 |
| 60 | device | none | 5 | 22.4 (3.5) | 10.0 (4.0) | -25.9 (0.2) | 0.5 (0.0) | 0.3 (0.2) | 57.7 (0.0) | 72.6 (0.3) | 76.5 (1.1) | 0.5 (0.1) | 62.0 (2.6) | 71.4 (1.1) | 1.00 | 1.00 | -28.4 (0.0) | - | - | 1.000 (0.000) | 0 |
| 60 | cloud | 5g | 5 | 23.6 (2.5) | 12.0 (2.2) | -25.9 (0.1) | 0.4 (0.0) | 0.4 (0.1) | 57.7 (0.0) | 66.5 (3.5) | 124.3 (42.8) | 1.3 (0.2) | 63.6 (7.2) | 68.2 (5.4) | 1.00 | 1.00 | -27.2 (2.7) | 20.8 / 29.3 | 31.5 / 67.0 | 1.000 (0.000) | 0 |
| 60 | cloud | none | 5 | 24.2 (1.4) | 16.2 (1.1) | -25.4 (0.6) | 0.3 (0.0) | 0.5 (0.0) | 57.7 (0.1) | 30.0 (0.1) | 31.4 (0.2) | 0.6 (0.2) | 38.0 (1.0) | 99.6 (0.5) | 1.00 | 1.00 | -27.6 (0.6) | - | - | 1.000 (0.000) | 0 |
| 60 | cloud | wifi | 5 | 24.3 (1.4) | 13.3 (2.2) | -25.9 (0.1) | 0.4 (0.1) | 0.4 (0.1) | 57.8 (0.0) | 52.3 (1.0) | 56.3 (2.1) | 1.5 (0.2) | 52.4 (2.3) | 82.6 (1.1) | 1.00 | 1.00 | -28.3 (0.1) | 11.1 / 12.9 | 10.8 / 12.0 | 1.000 (0.000) | 0 |

## Device vs cloud and flags

- 20 mph car, cloud/none minus device: brake-received distance +8.4 m, stop distance +8.4 m (positive = cloud brakes earlier / stops farther from the obstacle), e2e p50 -42 ms.
- 20 mph car, cloud/wifi minus device: brake-received distance +11.5 m, stop distance +11.4 m (positive = cloud brakes earlier / stops farther from the obstacle), e2e p50 -19 ms.
- 20 mph car, cloud/5g minus device: brake-received distance +8.9 m, stop distance +8.9 m (positive = cloud brakes earlier / stops farther from the obstacle), e2e p50 -5 ms.
- 40 mph car, cloud/none minus device: brake-received distance +9.0 m, stop distance +9.3 m (positive = cloud brakes earlier / stops farther from the obstacle), e2e p50 -41 ms.
- 40 mph car, cloud/wifi minus device: brake-received distance +5.8 m, stop distance +6.0 m (positive = cloud brakes earlier / stops farther from the obstacle), e2e p50 -18 ms.
- 40 mph car, cloud/5g minus device: brake-received distance +11.5 m, stop distance +12.0 m (positive = cloud brakes earlier / stops farther from the obstacle), e2e p50 -4 ms.
- 60 mph car, cloud/none minus device: brake-received distance +11.9 m, stop distance +11.8 m (positive = cloud brakes earlier / stops farther from the obstacle), e2e p50 -43 ms.
- 60 mph car, cloud/wifi minus device: brake-received distance +7.1 m, stop distance +7.0 m (positive = cloud brakes earlier / stops farther from the obstacle), e2e p50 -20 ms.
- 60 mph car, cloud/5g minus device: brake-received distance -2.2 m, stop distance -1.1 m (positive = cloud brakes earlier / stops farther from the obstacle), e2e p50 -6 ms.
- 20 mph person, cloud/none minus device: brake-received distance +3.1 m, stop distance +3.1 m (positive = cloud brakes earlier / stops farther from the obstacle), e2e p50 -42 ms.
- 20 mph person, cloud/wifi minus device: brake-received distance +1.2 m, stop distance +1.2 m (positive = cloud brakes earlier / stops farther from the obstacle), e2e p50 -20 ms.
- 20 mph person, cloud/5g minus device: brake-received distance -2.4 m, stop distance -2.4 m (positive = cloud brakes earlier / stops farther from the obstacle), e2e p50 -7 ms.
- 40 mph person, cloud/none minus device: brake-received distance +2.2 m, stop distance +1.9 m (positive = cloud brakes earlier / stops farther from the obstacle), e2e p50 -43 ms.
- 40 mph person, cloud/wifi minus device: brake-received distance -0.9 m, stop distance -1.0 m (positive = cloud brakes earlier / stops farther from the obstacle), e2e p50 -20 ms.
- 40 mph person, cloud/5g minus device: brake-received distance -1.8 m, stop distance -1.9 m (positive = cloud brakes earlier / stops farther from the obstacle), e2e p50 -6 ms.
- 60 mph person, cloud/none minus device: brake-received distance +6.2 m, stop distance +0.5 m (positive = cloud brakes earlier / stops farther from the obstacle), e2e p50 -43 ms.
- 60 mph person, cloud/wifi minus device: brake-received distance +3.3 m, stop distance -0.1 m (positive = cloud brakes earlier / stops farther from the obstacle), e2e p50 -20 ms.
- 60 mph person, cloud/5g minus device: brake-received distance +2.0 m, stop distance -0.1 m (positive = cloud brakes earlier / stops farther from the obstacle), e2e p50 -6 ms.

### Flags

- 60 mph car cloud/5g: collision rate 0.20
- 20 mph person cloud/5g: unsafe-stop rate 0.20 without collision
- 40 mph person device/none: collision rate 0.80
- 40 mph person cloud/5g: collision rate 1.00
- 40 mph person cloud/none: collision rate 0.80
- 40 mph person cloud/wifi: collision rate 0.80
- 60 mph person device/none: collision rate 1.00
- 60 mph person cloud/5g: collision rate 1.00
- 60 mph person cloud/none: collision rate 1.00
- 60 mph person cloud/wifi: collision rate 1.00

120 runs aggregated, 0 failed after retries.
