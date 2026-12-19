"""Colour-order probe: spawn a known red car in front of a camera and check that the captured frame shows it red (R > B).

    python -m tools.colour_probe [--host H] [--port P]       # exit 0 when red, 1 (loudly) when the frame is blue-cast or R/B swapped

A render script calls ``probe(client, world)`` once at the start; it raises ``RuntimeError`` when the car is not red. The check itself
(``red_fraction``, ``check_red``) is pure numpy on an RGB array.
"""
import argparse
import queue
import sys
import time

import numpy as np

PATCH = (0.35, 0.40, 0.65, 0.75)       # the central part of the frame where the car stands (x1, y1, x2, y2 as fractions)
MIN_RED_FRACTION = 0.15


def red_fraction(rgb):
    """Fractions ``(red, blue)`` of the central patch's pixels that are clearly red-dominant (R - B > 40) and blue-dominant (B - R > 40)."""
    h, w = rgb.shape[:2]
    patch = rgb[int(PATCH[1] * h):int(PATCH[3] * h), int(PATCH[0] * w):int(PATCH[2] * w)].astype(int)
    d = patch[:, :, 0] - patch[:, :, 2]
    return float((d > 40).mean()), float((d < -40).mean())


def check_red(rgb):
    """None when the patch is red (R > B), else a message."""
    red, blue = red_fraction(rgb)
    if red < MIN_RED_FRACTION or red <= blue:
        return "colour probe FAILED: the red car is not red (%.0f%% red-dominant vs %.0f%% blue-dominant pixels): R/B swap or a broken render" % (100 * red, 100 * blue)
    return None


def probe(client, world):
    """Spawn a red car and a camera behind it, capture a frame, check it; always cleans up. Raises RuntimeError on a failed check."""
    import carla

    settings = world.get_settings()
    world.apply_settings(carla.WorldSettings(synchronous_mode=True, fixed_delta_seconds=0.05))
    bl, spawned = world.get_blueprint_library(), []
    try:
        sp = world.get_map().get_spawn_points()[5]
        car_bp = bl.find("vehicle.tesla.model3")
        car_bp.set_attribute("color", "255,0,0")
        car = world.spawn_actor(car_bp, carla.Transform(sp.location + carla.Location(z=0.3), sp.rotation))
        spawned.append(car)
        cam_bp = bl.find("sensor.camera.rgb")
        for k, v in (("image_size_x", "640"), ("image_size_y", "360"), ("fov", "90")):
            cam_bp.set_attribute(k, v)
        f = sp.get_forward_vector()
        cam = world.spawn_actor(cam_bp, carla.Transform(carla.Location(sp.location.x - 6 * f.x, sp.location.y - 6 * f.y, sp.location.z + 1.6),
                                                        carla.Rotation(pitch=-6, yaw=sp.rotation.yaw)))
        spawned.append(cam)
        q = queue.Queue()
        cam.listen(q.put)
        for _ in range(12):
            world.tick()
        time.sleep(1.0)
        img = None
        while not q.empty():
            img = q.get()
        if img is None:
            raise RuntimeError("colour probe: no frame captured")
        bgr = np.frombuffer(img.raw_data, np.uint8).reshape(img.height, img.width, 4)[:, :, :3]
        msg = check_red(np.ascontiguousarray(bgr[:, :, ::-1]))
        if msg:
            raise RuntimeError(msg)
    finally:
        for a in reversed(spawned):
            try:
                a.destroy()
            except RuntimeError:
                pass
        world.apply_settings(settings)
        world.tick() if settings.synchronous_mode else None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=2000)
    a = ap.parse_args(argv)
    import carla

    client = carla.Client(a.host, a.port)
    client.set_timeout(60.0)
    try:
        probe(client, client.get_world())
    except RuntimeError as e:
        print(e)
        return 1
    print("colour probe OK: the red car is red")
    return 0


if __name__ == "__main__":
    sys.exit(main())
