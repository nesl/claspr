"""Convert the earlier Orin rung runs (results/summaries/orin_profiling.md: qwen3b_decision, qwen3b_grounding;
vLLM 0.20 bf16, existing wrappers, unconstrained decoding, grounding on stride-2 frames) into ablation cell files."""
import json
import sys

import pandas as pd

SRC = sys.argv[1]       # dir with all_<rung>.csv copied from the Orin (~/claspr/results/<rung>/)
OUT = sys.argv[2]
for rung, cell in (("qwen3b_decision", "qwen25vl_3b__decision__480000__none__bf16"),
                   ("qwen3b_grounding", "qwen25vl_3b__full__480000__none__bf16")):
    d = pd.read_csv("%s/all_%s.csv" % (SRC, rung), keep_default_na=False)
    d = d[d.phase == "acc"]
    with open("%s/%s.jsonl" % (OUT, cell), "w") as f:
        for _, r in d.iterrows():
            f.write(json.dumps({"tag": r.tag, "cap_idx": int(r.cap_idx), "wall_ms": r.wall_ms, "timing": json.loads(r.timing),
                                "dets": json.loads(r.detections), "raw": r.raw[:300]}) + "\n")
    open("%s/%s.done" % (OUT, cell), "w").write("ingested from earlier orin run (existing wrapper, unconstrained)")
    print(cell, len(d))
