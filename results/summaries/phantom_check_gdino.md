# Phantom check: Grounding DINO tiny, 30 mph pedestrian, edge (A6000, no network), fixed W=0.5 s vs rate-aware window

Rule A phantom = some frame of the firing set has no qualifying detection with IoU >= 0.3 to the projected GT box (analysis/phantom.py). Rate-aware W = max(0.5 s, 1.2*(k-1)*p90 inter-result interval), k=2. Camera 10 fps, latest_only, warm-up 10, JPEG q90 framing.

| trigger | rep | brake rx (m) | first firing frame dist (m) | firing frames matched / total | phantom A | W at firing frame (s) | median W (s) | collided | stop (m) | first-det frame |
|---|---|---|---|---|---|---|---|---|---|---|
| ph_fixed | 1 | 160.0 | 169.4 | 0 / 2 | True | 0.50 | 0.50 | False | 149.1 | 25 |
| ph_fixed | 2 | 208.1 | 213.3 | 0 / 2 | True | 0.50 | 0.50 | False | 196.5 | 12 |
| ph_fixed | 3 | 44.6 | 52.1 | 0 / 2 | True | 0.50 | 0.50 | False | 34.5 | 82 |
| ph_rate | 1 | 161.4 | 167.4 | 0 / 2 | True | 0.50 | 0.50 | False | 150.7 | 31 |
| ph_rate | 2 | 42.6 | 47.9 | 0 / 2 | True | 0.50 | 0.50 | False | 33.3 | 83 |
| ph_rate | 3 | 45.0 | 50.0 | 0 / 2 | True | 0.50 | 0.50 | False | 34.9 | 84 |

Phantom brakes (rule A): ph_fixed 3 of 3 runs; ph_rate 3 of 3 runs
