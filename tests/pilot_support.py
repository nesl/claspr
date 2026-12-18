"""Hooks for running pilots/run.py against the fake world in a child process (PILOT_CONNECT=tests.pilot_support:connect)."""
import time

from scenarios import b2
from tests import fake_carla as fc

globals().update({k: v for k, v in vars(b2).items() if not k.startswith("__")})   # the B2 pilot's whole module interface
HANG_AT_TICK = 45


def connect(host, port):
    fc.install()
    ctx = fc.make_ctx()
    return None, ctx.world


def step(tick):
    """The B2 pilot, but a hung call (nothing the run's own wall check can interrupt) at one tick of a variant named by the host."""
    if tick >= HANG_AT_TICK and _hang():
        time.sleep(3600)
    return b2.step(tick)


def _hang():
    import os
    return os.environ.get("PILOT_HANG") == "1"
