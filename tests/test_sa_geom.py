import math

import numpy as np

from runners.sa.geom import (Camera, SpeedWindow, box_corners_world, central_depth, decode_depth,
                             encode_depth, iou, project_box, ray_obb_distance)


def test_depth_decode_synthetic():
    h, w = 4, 5
    d = np.linspace(0.5, 900.0, h * w).reshape(h, w)
    raw = encode_depth(d, h, w)
    out = decode_depth(raw, h, w)
    assert np.max(np.abs(out - d)) < 1e-3          # 24-bit quantisation: 1000/2^24 m


def test_depth_decode_byte_order():
    # BGRA pixel with only R=255: depth = 255/(2^24-1)*1000 (not B-weighted)
    raw = bytes([0, 0, 255, 255])
    assert abs(decode_depth(raw, 1, 1)[0, 0] - 255 / (256 ** 3 - 1) * 1000) < 1e-6
    raw = bytes([255, 255, 255, 255])               # far plane
    assert abs(decode_depth(raw, 1, 1)[0, 0] - 1000.0) < 1e-3
    raw = bytes([1, 0, 0, 255])                     # B=1 -> 65536 counts
    assert abs(decode_depth(raw, 1, 1)[0, 0] - 65536 / (256 ** 3 - 1) * 1000) < 1e-6


def test_camera_roundtrip():
    cam = Camera(14, 101.6, 5.0, 0, -3, 800, 600, 90)
    assert abs(cam.f - 400.0) < 1e-9
    p = np.array([[60.0, 105.4, 0.8]])
    u, v, z = cam.project(p)
    q = cam.backproject(u[0], v[0], z[0])
    assert np.allclose(q, p[0], atol=1e-6)
    # a point straight ahead along the optical axis projects to the image centre
    u, v, z = cam.project((cam.pos + 30 * cam.fwd)[None])
    assert abs(u[0] - 400) < 1e-6 and abs(v[0] - 300) < 1e-6
    # target to the right (+y) appears right of centre, lower objects appear lower
    u, v, _ = cam.project(np.array([[60.0, 110.0, 0.0]]))
    assert u[0] > 400 and v[0] > 300


def test_box_and_ray():
    cor = box_corners_world(100, 105.4, 0.8, 180, 2.0, 0.9, 0.7)
    assert cor[:, 0].min() == 98 and cor[:, 0].max() == 102
    d = ray_obb_distance([0, 105.4, 0.8], [100, 105.4, 0.8], [100, 105.4, 0.8], 180, 2.0, 0.9, 0.7)
    assert abs(d - 98.0) < 1e-9
    assert math.isnan(ray_obb_distance([0, 0, 0.8], [100, 105.4, 0.8], [100, 120, 0.8], 0, 2, 0.9, 0.7))
    assert abs(iou((0, 0, 10, 10), (5, 0, 15, 10)) - 1 / 3) < 1e-9
    cam = Camera(14, 101.6, 5.0, 0, -3, 800, 600, 90)
    assert project_box(cam, cor) is not None
    assert project_box(cam, box_corners_world(0, 105, 0.8, 0, 2, 1, 1)) is None   # behind the camera


def test_central_depth_ignores_far():
    d = np.full((100, 100), 1000.0, np.float32)
    d[40:60, 40:60] = 50.0
    assert central_depth(d, (30, 30, 70, 70)) == 50.0
    assert np.isnan(central_depth(np.full((10, 10), 1000.0, np.float32), (2, 2, 8, 8)))


def test_speed_window_constant_velocity_with_noise():
    rng = np.random.default_rng(0)
    sw = SpeedWindow(10)
    v = np.array([-10.0, 0.0, 0.0])
    errs, est = [], None
    for k in range(60):
        t = 0.1 * k
        pos = np.array([150.0, 105.4, 0.8]) + v * t + rng.normal(0, 0.15, 3)
        est = sw.add(t, pos)
        if k < 9:
            assert est is None
        else:
            errs.append(est - 10.0)
    assert abs(np.mean(errs)) < 0.5 and np.std(errs) < 1.5
    # noise-free is exact, also with irregular timestamps
    sw = SpeedWindow(10)
    for t in np.cumsum(rng.uniform(0.05, 0.3, 20)):
        est = sw.add(t, np.array([100.0, 0, 0]) + v * t)
    assert abs(est - 10.0) < 1e-9


def test_ground_point_roundtrip():
    from runners.sa.geom import ground_point
    cam = Camera(14, 101.6, 5.0, 0, -3, 800, 600, 90)
    u, v, _ = cam.project(np.array([[80.0, 105.4, 0.0]]))
    g = ground_point(cam, u[0], v[0], 0.0)
    assert np.allclose(g, [80.0, 105.4, 0.0], atol=1e-6)
    assert ground_point(cam, 400, 100, 0.0) is None     # above the horizon
