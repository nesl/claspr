"""Along-route distance for scenarios whose road is not aligned with the CARLA y axis.

SB (no `route` key): distance to the obstacle is ego_y - obstacle_y (the ego drives toward -y), exactly as before.
Scenarios with a `route` block (SB_long): distance = projection of (obstacle - ego) on the unit heading of the ego spawn.
The route block is {yaw: deg} (heading of the lane, the same as the ego spawn yaw); both reduce to the SB rule for yaw -90.
Pure python, no CARLA import.
"""
import math


def obstacle_xy(scn):
    s = scn["obstacle"]["spawn"]
    return s["x"], s["y"]


def along_dist(scn, x, y):
    """Distance (m, origin to origin) from the ego position (x, y) to the obstacle along the route; negative once passed."""
    route = scn.get("route")
    if not route:
        return y - scn["obstacle"]["spawn"]["y"]
    ox, oy = obstacle_xy(scn)
    yaw = math.radians(route["yaw"])
    return (ox - x) * math.cos(yaw) + (oy - y) * math.sin(yaw)


def travelled(scn, x, y):
    """Distance travelled along the route from the ego spawn (route scenarios only)."""
    e = scn["ego"]["spawn"]
    yaw = math.radians(scn["route"]["yaw"])
    return (x - e["x"]) * math.cos(yaw) + (y - e["y"]) * math.sin(yaw)


def speed_force_due(scn, x, y):
    """Has the ego reached the point where the target speed is forced (once)? SB: y below `when_y_below`;
    route scenarios: travelled >= `when_travelled_m` (SB's rule, 10 m after the spawn, expressed along the route)."""
    sf = scn["ego"]["speed_force"]
    if "when_travelled_m" in sf:
        return travelled(scn, x, y) >= sf["when_travelled_m"]
    return y < sf["when_y_below"]
