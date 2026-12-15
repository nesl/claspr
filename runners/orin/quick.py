import sys, json, pandas as pd, numpy as np
for p in sys.argv[1:]:
    d = pd.read_csv(p, keep_default_na=False); l = d[d.phase == "lat"]
    t = l.timing.apply(json.loads); 
    print(p.split("/")[-2], len(l), "total p50/p95/p99 %.1f %.1f %.1f" % tuple(np.percentile(l.wall_ms, [50, 95, 99])),
          "pre %.1f model %.1f post %.1f" % tuple(np.median([x.get(k, 0) for x in t]) for k in ("preprocess_ms", "model_ms", "postprocess_ms")))
