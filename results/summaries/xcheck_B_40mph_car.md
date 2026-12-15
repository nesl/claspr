| condition | pipeline | n | first detection m | brake received m | stop m | server ms (trigger) | server ms all frames p50/p90 | e2e ms | sim/wall | speed mph | send fps | queue wait p90 ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cloud | original (0.9.10.1) | 5 | 114.5 (sd 1.0) | 102.7 (sd 1.0) | 83.1 (sd 4.7) | 33.3 (sd 0.1) | 33.0/33.5 | 57 (sd 3) | 1.000 (0.999-1.001) | 37.2 (sd 0.2) | n/a | n/a |
| cloud | CLASPR (0.9.15) | 5 | 108.5 (sd 4.8) | 93.8 (sd 4.8) | 73.7 (sd 4.8) | 30.3 (sd 0.3) | 29.9/31.1 | 60 (sd 0) | 0.992 (0.991-0.992) | 39.4 (sd 0.2) | 16.1 (sd 0.1) | 246 (sd 83) |
| device | original (0.9.10.1) | 5 | 100.0 (sd 2.1) | 67.4 (sd 0.8) | 47.1 (sd 5.1) | 72.5 (sd 2.1) | 72.2/75.9 | 970 (sd 132) | 1.000 (1.000-1.001) | 37.5 (sd 0.2) | n/a | n/a |
| device | CLASPR (0.9.15) | 5 | 94.4 (sd 3.1) | 62.2 (sd 3.2) | 42.9 (sd 3.3) | 72.8 (sd 1.3) | 72.1/76.0 | 843 (sd 74) | 0.993 (0.993-0.994) | 39.0 (sd 0.1) | 16.1 (sd 0.1) | 890 (sd 54) |
| cloud | Ch3 stored (final/p50) | 10 | 116.1 | 95.7 | 68.4 | 47 | | 100 | | | | |
| device | Ch3 stored (final/p50) | 10 | 97.8 | 73.0 | 46.4 | 73 | | 350 | | | | |

Trend (cloud minus device, mean):

| pipeline | first detection m | brake received m | stop m |
|---|---|---|---|
| original (0.9.10.1) | +14.4 | +35.3 | +36.0 |
| CLASPR (0.9.15) | +14.1 | +31.6 | +30.8 |
| Ch3 stored | +18.3 | +22.7 | +22.0 |
