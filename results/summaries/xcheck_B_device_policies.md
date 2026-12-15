| config | n | e2e p50/p90 (ms) | queue wait p90 (ms) | frames dropped / sent | frame age at actuation (ms) | first detection (m) | brake received (m) | stop (m) | first det to brake (s) | TTC at brake (s) | speed at first det (mph) | send fps | warm-up (ms) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| latest_only, warm-up 10 | 5 | 95 / 109 | 0 | 65 / 61 | 214 | 92.2 (sd 2.1) | 83.4 (sd 2.0) | 65.3 (sd 2.0) | 0.52 | 4.76 | 37.8 | 6.4 | 673 |
| fifo_all, warm-up 10 | 5 | 96 / 128 | 226 | 9 / 107 | 168 | 93.4 (sd 0.8) | 86.8 (sd 1.3) | 68.6 (sd 1.2) | 0.38 | 5.02 | 37.8 | 10.3 | 663 |
| fifo_all, warm-up 0 (Ch3 parity) | 5 | 109 / 119 | 783 | 9 / 107 | 173 | 91.5 (sd 1.9) | 84.9 (sd 1.9) | 66.5 (sd 2.0) | 0.38 | 4.86 | 38.1 | 10.4 | 0 |
