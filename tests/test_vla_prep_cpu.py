"""Model-side check on CPU against the saved real inputs (results/sl/dump/step*.pt): the server's prompt tokenisation must equal the
agent's token ids, the image tensor shape must be the agent's. Skipped when the SimLingo clone / env is not available."""
import glob
import os

import numpy as np
from runners.paths import ROOT
try:
    import pytest
except ImportError:      # claspr-simlingo env has no pytest: run the function directly
    class pytest:
        mark = type("m", (), {"skipif": staticmethod(lambda *a, **k: (lambda f: f))})

SL = os.environ.get("SL_DIR", os.path.join(ROOT, "third_party/simlingo"))
DUMPS = sorted(glob.glob(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results/sl/dump/step*.pt")))




@pytest.mark.skipif(not (os.path.isdir(SL) and DUMPS), reason="no clone/dumps")
def test_prompt_ids_and_shapes_match_dump():
    import torch
    from runners.simlingo.server import Predictor
    cwd = os.getcwd()
    try:
        p = Predictor(device="cpu", load_model=False)
        for d in DUMPS:
            ref = torch.load(d, map_location="cpu", weights_only=False)["input"]
            speed, tp = float(ref["vehicle_speed"][0, 0]), np.array([ref["target_point"][0].numpy(), ref["target_point"][0].numpy() + 5])
            p.device = torch.device("cpu")
            ll, n = p._prompt(speed, tp)
            assert ll.phrase_ids.cpu().tolist() == ref["prompt"].phrase_ids.cpu().tolist()
            rgb = np.full((512, 1024, 3), 100, np.uint8)
            di, _ = p.preprocess(rgb, speed, tp)
            assert tuple(di.camera_images.shape) == tuple(ref["camera_images"].shape)
            ri = ref["camera_intrinsics"]
            ri = ri[0] if isinstance(ri, tuple) else ri
            assert torch.allclose(di.camera_intrinsics.cpu().view(1, 3, 3), ri.cpu().view(1, 3, 3), atol=1e-3)
    finally:
        os.chdir(cwd)
