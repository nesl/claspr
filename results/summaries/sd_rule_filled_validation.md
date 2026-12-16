### holdout `none`, utilisation 0.300 (prior)

agreement with profile optimum 2/6, with empirical-table pick 0/2, mean EMERGENCY regret in expected T_brake 39.1 ms, Spearman(pred, observed service p90) 0.95

| rung@placement | predicted service ms | observed p90 ms | pred/obs |
|---|---|---|---|
| gdino_tiny@edge_a6000 | 174.3 | 166.5 | 1.05 |
| yolo11m@cloud | 7.9 | 7.2 | 1.10 |
| yolo11m@device_orin | 23.4 | 12.4 | 1.89 |
| yolo11m@edge_a6000 | 7.9 | 7.2 | 1.10 |
| yolo11n@device_orin | 4.0 | 8.6 | 0.47 |
| yolo11x@cloud | 18.8 | 12.3 | 1.53 |
| yolo11x@edge_a6000 | 18.8 | 12.3 | 1.53 |
| yoloworld@cloud | 24.4 | 13.8 | 1.77 |
| yoloworld@edge_a6000 | 24.4 | 13.8 | 1.77 |

| phase | net | rule pick (predicted) | profile optimum (observed) | empirical pick | agree profile | agree emp | regret ms |
|---|---|---|---|---|---|---|---|
| FOLLOW | wifi | yolo11m@device_orin | yolo11m@device_orin | None | True | None | None |
| EMERGENCY | wifi | yolo11x@edge_a6000 | yolo11m@device_orin | yoloworld@edge_a6000 | False | False | 24.299999999999983 |
| SURVEIL | wifi | gdino_tiny@edge_a6000 | yoloworld@edge_a6000 | None | False | None | None |
| FOLLOW | 5g | yolo11m@device_orin | yolo11m@device_orin | None | True | None | None |
| EMERGENCY | 5g | yolo11x@edge_a6000 | yolo11m@device_orin | yoloworld@edge_a6000 | False | False | 53.97040000000004 |
| SURVEIL | 5g | gdino_tiny@edge_a6000 | yoloworld@edge_a6000 | None | False | None | None |

### holdout `placement:device_orin`, utilisation 0.300 (prior)

agreement with profile optimum 6/6, with empirical-table pick 2/2, mean EMERGENCY regret in expected T_brake 0.0 ms, Spearman(pred, observed service p90) n/a

| rung@placement | predicted service ms | observed p90 ms | pred/obs |
|---|---|---|---|
| yolo11m@device_orin | 23.4 | 12.4 | 1.89 |
| yolo11n@device_orin | 4.0 | 8.6 | 0.47 |

| phase | net | rule pick (predicted) | profile optimum (observed) | empirical pick | agree profile | agree emp | regret ms |
|---|---|---|---|---|---|---|---|
| FOLLOW | wifi | yolo11m@device_orin | yolo11m@device_orin | None | True | None | None |
| EMERGENCY | wifi | yolo11m@device_orin | yolo11m@device_orin | yolo11m@device_orin | True | True | 0.0 |
| SURVEIL | wifi | yolo11m@device_orin | yolo11m@device_orin | None | True | None | None |
| FOLLOW | 5g | yolo11m@device_orin | yolo11m@device_orin | None | True | None | None |
| EMERGENCY | 5g | yolo11m@device_orin | yolo11m@device_orin | yolo11m@device_orin | True | True | 0.0 |
| SURVEIL | 5g | yolo11m@device_orin | yolo11m@device_orin | None | True | None | None |

### holdout `placement:device_orin`, utilisation 0.329 (fitted on the other placements)

agreement with profile optimum 6/6, with empirical-table pick 2/2, mean EMERGENCY regret in expected T_brake 0.0 ms, Spearman(pred, observed service p90) n/a

| rung@placement | predicted service ms | observed p90 ms | pred/obs |
|---|---|---|---|
| yolo11m@device_orin | 21.5 | 12.4 | 1.74 |
| yolo11n@device_orin | 3.9 | 8.6 | 0.45 |

| phase | net | rule pick (predicted) | profile optimum (observed) | empirical pick | agree profile | agree emp | regret ms |
|---|---|---|---|---|---|---|---|
| FOLLOW | wifi | yolo11m@device_orin | yolo11m@device_orin | None | True | None | None |
| EMERGENCY | wifi | yolo11m@device_orin | yolo11m@device_orin | yolo11m@device_orin | True | True | 0.0 |
| SURVEIL | wifi | yolo11m@device_orin | yolo11m@device_orin | None | True | None | None |
| FOLLOW | 5g | yolo11m@device_orin | yolo11m@device_orin | None | True | None | None |
| EMERGENCY | 5g | yolo11m@device_orin | yolo11m@device_orin | yolo11m@device_orin | True | True | 0.0 |
| SURVEIL | 5g | yolo11m@device_orin | yolo11m@device_orin | None | True | None | None |

### holdout `placement:edge_a6000`, utilisation 0.300 (prior)

agreement with profile optimum 2/6, with empirical-table pick 0/2, mean EMERGENCY regret in expected T_brake 39.1 ms, Spearman(pred, observed service p90) 1.00

| rung@placement | predicted service ms | observed p90 ms | pred/obs |
|---|---|---|---|
| gdino_tiny@edge_a6000 | 174.3 | 166.5 | 1.05 |
| yolo11m@edge_a6000 | 7.9 | 7.2 | 1.10 |
| yolo11x@edge_a6000 | 18.8 | 12.3 | 1.53 |
| yoloworld@edge_a6000 | 24.4 | 13.8 | 1.77 |

| phase | net | rule pick (predicted) | profile optimum (observed) | empirical pick | agree profile | agree emp | regret ms |
|---|---|---|---|---|---|---|---|
| FOLLOW | wifi | yolo11m@edge_a6000 | yolo11m@edge_a6000 | None | True | None | None |
| EMERGENCY | wifi | yolo11x@edge_a6000 | yolo11m@device_orin | yoloworld@edge_a6000 | False | False | 24.299999999999983 |
| SURVEIL | wifi | gdino_tiny@edge_a6000 | yoloworld@edge_a6000 | None | False | None | None |
| FOLLOW | 5g | yolo11m@edge_a6000 | yolo11m@edge_a6000 | None | True | None | None |
| EMERGENCY | 5g | yolo11x@edge_a6000 | yolo11m@device_orin | yoloworld@edge_a6000 | False | False | 53.97040000000004 |
| SURVEIL | 5g | gdino_tiny@edge_a6000 | yoloworld@edge_a6000 | None | False | None | None |

### holdout `placement:edge_a6000`, utilisation 0.352 (fitted on the other placements)

agreement with profile optimum 2/6, with empirical-table pick 0/2, mean EMERGENCY regret in expected T_brake 39.1 ms, Spearman(pred, observed service p90) 1.00

| rung@placement | predicted service ms | observed p90 ms | pred/obs |
|---|---|---|---|
| gdino_tiny@edge_a6000 | 148.8 | 166.5 | 0.89 |
| yolo11m@edge_a6000 | 7.0 | 7.2 | 0.98 |
| yolo11x@edge_a6000 | 16.3 | 12.3 | 1.33 |
| yoloworld@edge_a6000 | 21.1 | 13.8 | 1.53 |

| phase | net | rule pick (predicted) | profile optimum (observed) | empirical pick | agree profile | agree emp | regret ms |
|---|---|---|---|---|---|---|---|
| FOLLOW | wifi | yolo11m@edge_a6000 | yolo11m@edge_a6000 | None | True | None | None |
| EMERGENCY | wifi | yolo11x@edge_a6000 | yolo11m@device_orin | yoloworld@edge_a6000 | False | False | 24.299999999999983 |
| SURVEIL | wifi | gdino_tiny@edge_a6000 | yoloworld@edge_a6000 | None | False | None | None |
| FOLLOW | 5g | yolo11m@edge_a6000 | yolo11m@edge_a6000 | None | True | None | None |
| EMERGENCY | 5g | yolo11x@edge_a6000 | yolo11m@device_orin | yoloworld@edge_a6000 | False | False | 53.97040000000004 |
| SURVEIL | 5g | gdino_tiny@edge_a6000 | yoloworld@edge_a6000 | None | False | None | None |

### holdout `placement:cloud`, utilisation 0.300 (prior)

agreement with profile optimum 4/6, with empirical-table pick 0/0, mean EMERGENCY regret in expected T_brake 15.4 ms, Spearman(pred, observed service p90) 1.00

| rung@placement | predicted service ms | observed p90 ms | pred/obs |
|---|---|---|---|
| yolo11m@cloud | 7.9 | 7.2 | 1.10 |
| yolo11x@cloud | 18.8 | 12.3 | 1.53 |
| yoloworld@cloud | 24.4 | 13.8 | 1.77 |

| phase | net | rule pick (predicted) | profile optimum (observed) | empirical pick | agree profile | agree emp | regret ms |
|---|---|---|---|---|---|---|---|
| FOLLOW | wifi | yolo11m@cloud | yolo11m@cloud | None | True | None | None |
| EMERGENCY | wifi | yolo11x@cloud | yolo11m@cloud | None | False | None | 15.360000000000014 |
| SURVEIL | wifi | yoloworld@cloud | yoloworld@cloud | None | True | None | None |
| FOLLOW | 5g | yolo11m@cloud | yolo11m@cloud | None | True | None | None |
| EMERGENCY | 5g | yolo11x@cloud | yolo11m@cloud | None | False | None | 15.360000000000014 |
| SURVEIL | 5g | yoloworld@cloud | yoloworld@cloud | None | True | None | None |

### holdout `placement:cloud`, utilisation 0.252 (fitted on the other placements)

agreement with profile optimum 4/6, with empirical-table pick 0/0, mean EMERGENCY regret in expected T_brake 15.4 ms, Spearman(pred, observed service p90) 1.00

| rung@placement | predicted service ms | observed p90 ms | pred/obs |
|---|---|---|---|
| yolo11m@cloud | 9.0 | 7.2 | 1.25 |
| yolo11x@cloud | 22.0 | 12.3 | 1.79 |
| yoloworld@cloud | 28.7 | 13.8 | 2.08 |

| phase | net | rule pick (predicted) | profile optimum (observed) | empirical pick | agree profile | agree emp | regret ms |
|---|---|---|---|---|---|---|---|
| FOLLOW | wifi | yolo11m@cloud | yolo11m@cloud | None | True | None | None |
| EMERGENCY | wifi | yolo11x@cloud | yolo11m@cloud | None | False | None | 15.360000000000014 |
| SURVEIL | wifi | yoloworld@cloud | yoloworld@cloud | None | True | None | None |
| FOLLOW | 5g | yolo11m@cloud | yolo11m@cloud | None | True | None | None |
| EMERGENCY | 5g | yolo11x@cloud | yolo11m@cloud | None | False | None | 15.360000000000014 |
| SURVEIL | 5g | yoloworld@cloud | yoloworld@cloud | None | True | None | None |

### holdout `net:5g`, utilisation 0.300 (prior)

agreement with profile optimum 1/3, with empirical-table pick 0/1, mean EMERGENCY regret in expected T_brake 54.0 ms, Spearman(pred, observed service p90) 0.95

| rung@placement | predicted service ms | observed p90 ms | pred/obs |
|---|---|---|---|
| gdino_tiny@edge_a6000 | 174.3 | 166.5 | 1.05 |
| yolo11m@cloud | 7.9 | 7.2 | 1.10 |
| yolo11m@device_orin | 23.4 | 12.4 | 1.89 |
| yolo11m@edge_a6000 | 7.9 | 7.2 | 1.10 |
| yolo11n@device_orin | 4.0 | 8.6 | 0.47 |
| yolo11x@cloud | 18.8 | 12.3 | 1.53 |
| yolo11x@edge_a6000 | 18.8 | 12.3 | 1.53 |
| yoloworld@cloud | 24.4 | 13.8 | 1.77 |
| yoloworld@edge_a6000 | 24.4 | 13.8 | 1.77 |

| phase | net | rule pick (predicted) | profile optimum (observed) | empirical pick | agree profile | agree emp | regret ms |
|---|---|---|---|---|---|---|---|
| FOLLOW | 5g | yolo11m@device_orin | yolo11m@device_orin | None | True | None | None |
| EMERGENCY | 5g | yolo11x@edge_a6000 | yolo11m@device_orin | yoloworld@edge_a6000 | False | False | 53.97040000000004 |
| SURVEIL | 5g | gdino_tiny@edge_a6000 | yoloworld@edge_a6000 | None | False | None | None |

### holdout `net:wifi`, utilisation 0.300 (prior)

agreement with profile optimum 1/3, with empirical-table pick 0/1, mean EMERGENCY regret in expected T_brake 24.3 ms, Spearman(pred, observed service p90) 0.95

| rung@placement | predicted service ms | observed p90 ms | pred/obs |
|---|---|---|---|
| gdino_tiny@edge_a6000 | 174.3 | 166.5 | 1.05 |
| yolo11m@cloud | 7.9 | 7.2 | 1.10 |
| yolo11m@device_orin | 23.4 | 12.4 | 1.89 |
| yolo11m@edge_a6000 | 7.9 | 7.2 | 1.10 |
| yolo11n@device_orin | 4.0 | 8.6 | 0.47 |
| yolo11x@cloud | 18.8 | 12.3 | 1.53 |
| yolo11x@edge_a6000 | 18.8 | 12.3 | 1.53 |
| yoloworld@cloud | 24.4 | 13.8 | 1.77 |
| yoloworld@edge_a6000 | 24.4 | 13.8 | 1.77 |

| phase | net | rule pick (predicted) | profile optimum (observed) | empirical pick | agree profile | agree emp | regret ms |
|---|---|---|---|---|---|---|---|
| FOLLOW | wifi | yolo11m@device_orin | yolo11m@device_orin | None | True | None | None |
| EMERGENCY | wifi | yolo11x@edge_a6000 | yolo11m@device_orin | yoloworld@edge_a6000 | False | False | 24.299999999999983 |
| SURVEIL | wifi | gdino_tiny@edge_a6000 | yoloworld@edge_a6000 | None | False | None | None |
