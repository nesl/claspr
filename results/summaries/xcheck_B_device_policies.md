| config | trigger | n | e2e p50/p90 (ms) | queue wait p90 (ms) | frames dropped / sent | frame age at actuation (ms) | first detection (m) | brake received (m) | stop (m) | first det to brake (s) | TTC at brake (s) | speed at first det (mph) | send fps | warm-up (ms) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| latest_only, warm-up 10 | time_window k=3 W=0.3 s | 5 | 73 / 74 | 1 | 58 / 72 | 180 | 85.7 (sd 4.6) | 77.5 (sd 4.2) | 60.1 (sd 4.2) | 0.46 | 4.42 | 37.8 | 7.1 | 760 |
| fifo_all, warm-up 10 | time_window k=3 W=0.3 s | 5 | 102 / 162 | 193 | 10 / 105 | 191 | 90.6 (sd 2.9) | 83.3 (sd 2.8) | 64.0 (sd 2.8) | 0.39 | 4.60 | 39.3 | 10.3 | 740 |
| latest_only, warm-up 10 | frames_3 | 5 | 73 / 74 | 1 | 58 / 70 | 196 | 90.7 (sd 1.3) | 81.6 (sd 1.0) | 63.7 (sd 0.8) | 0.51 | 4.62 | 38.1 | 7.1 | 720 |
