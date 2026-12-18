"""What the pilot runner hands every scenario (see docs/scenario_interface.md)."""
from dataclasses import dataclass, field
from typing import Any, List


@dataclass
class Ctx:
    client: Any
    world: Any
    map: Any
    bp_lib: Any
    spawn_points: List[Any]
    rng: Any                      # numpy Generator seeded with the run's seed
    out_dir: str
    tick_hz: int = 20
    cam_hz: int = 10
    dt: float = 0.05
    ego_bp: str = "vehicle.tesla.model3"
    options: dict = field(default_factory=dict)   # per-run scene options (--opt key=value), applied after every seeded draw
