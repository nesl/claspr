import math
import numpy as np

from runners.wam import epona_plan as ep


def test_rel_straight_south():
    # CARLA ego driving along -y (yaw -90): forward motion only
    ys = np.array([0.0, -1.0, -3.0])
    rel, ryaw = ep.carla_to_epona_rel([5, 5, 5], ys, [-90, -90, -90])
    assert np.allclose(rel[:, 0], [0, 1, 2]) and np.allclose(rel[:, 1], 0)
    assert np.allclose(ryaw, 0)


def test_left_turn_signs():
    # CARLA yaw decreasing = turning left (CCW seen from above)
    rel, ryaw = ep.carla_to_epona_rel([0, 1.0], [0, -0.1], [0, -10])
    assert ryaw[1, 0] > 0           # CCW positive in Epona
    assert rel[1, 1] > 0            # left positive


def test_plan_world_roundtrip():
    plan = np.array([[2.0, 0.5, 0.0], [4.0, 1.0, 0.0]])
    w = ep.plan_to_carla_world(plan, 10.0, 20.0, 37.0)
    e = ep.world_to_ego(w[:, :2], 10.0, 20.0, 37.0)
    assert np.allclose(e, plan[:, :2])


def test_prep_frame_shape_range():
    img = (np.random.rand(600, 800, 3) * 255).astype(np.uint8)
    for mode in ("crop", "squash"):
        a = ep.prep_frame(img, mode)
        assert a.shape == (3, 512, 1024) and a.dtype == np.float32
        assert -1.0 <= a.min() and a.max() <= 1.0


def test_score_plan_perfect(tmp_path):
    from runners.wam import carla_seq as cs
    d = tmp_path / "r"
    d.mkdir()
    t = np.arange(0, 12, 0.1)
    with open(d / "gt_frames.csv", "w") as f:
        f.write("cap_idx,capture_sim,ego_x,ego_y,ego_yaw\n")
        for i, tt in enumerate(t):
            f.write(f"{i},{tt},0,{-5*tt},-90\n")
    run = cs.Run(str(d))
    s = 40
    plan = np.array([[5 * 0.2 * k, 0, 0] for k in range(1, 16)])
    r = cs.score_plan(run, plan, s, s)
    assert r["fde3"] < 1e-6 and r["ade3"] < 1e-6
    r2 = cs.score_plan(run, plan, s, s + 5)   # 0.5 s stale, perfect model
    assert r2["fde1"] < 1e-6 and r2["fde3"] != r2["fde3"]  # beyond horizon -> NaN
    cv = cs.const_velocity_plan(run, s)
    assert np.allclose(cv[:, 0], plan[:, 0], atol=1e-6)


def test_planner_cpu_tiny_random_weights(monkeypatch):
    import os
    import pytest
    import sys
    if sys.version_info < (3, 10):
        pytest.skip("Epona repo needs python>=3.10")
    torch = pytest.importorskip("torch")
    pytest.importorskip("einops")
    if not os.path.isdir(ep.DEFAULT_REPO):
        pytest.skip("Epona repo not installed")
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *a, **k: self)
    monkeypatch.setattr(torch.nn.Module, "cuda", lambda self, *a, **k: self)
    monkeypatch.setattr(ep, "IMG_H", 64)
    monkeypatch.setattr(ep, "IMG_W", 128)
    ov = dict(image_size=(64, 128), n_layer=[2, 1, 1], n_head=4, n_embd=64,
              n_embd_dit_traj=64, n_head_dit_traj=2, n_layer_traj=[1, 1],
              axes_dim_dit_traj=[8, 12, 12])
    pl = ep.EponaPlanner(device="cpu", load_weights=False, num_steps=2,
                         dtype="bfloat16", cfg_overrides=ov)
    # DC-AE uses cuda-only autocast decorators: stub the encoder on CPU
    monkeypatch.setattr(pl.vae, "encode", lambda x: torch.randn(x.shape[0], 32, 2, 4))
    imgs = [(np.random.rand(600, 800, 3) * 255).astype(np.uint8)] * ep.COND_FRAMES
    rel = np.zeros((10, 2)); rel[:, 0] = 1.0
    r = pl.plan(imgs, rel, np.zeros((10, 1)))
    assert r.traj.shape == (ep.TRAJ_LEN, 3)
    assert {"encode", "stt", "traj_dit", "total"} <= set(r.timings_ms)
