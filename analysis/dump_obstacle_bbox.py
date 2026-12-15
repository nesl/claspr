"""Dump the obstacle bounding boxes (actor frame) used by the SB scenario to configs/obstacle_bbox.json.
    flock -x /tmp/claspr_a6000.lock python -m analysis.dump_obstacle_bbox   (spawns and removes the actors, CARLA port 2100)"""
import json
import os
import sys

import carla
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main(port=2100):
    scn = yaml.safe_load(open(os.path.join(ROOT, "configs/scenarios/SB.yaml")))
    c = carla.Client("127.0.0.1", port)
    c.set_timeout(30)
    w = c.load_world(scn["carla"]["map"])
    lib = w.get_blueprint_library()
    s = scn["obstacle"]["spawn"]
    out = {}
    for name in ("car", "person", "bike"):
        bp = lib.filter(scn["obstacle"][name])[0]
        a = w.spawn_actor(bp, carla.Transform(carla.Location(x=s["x"], y=s["y"], z=s["z"]), carla.Rotation(yaw=s["yaw"])))
        bb = a.bounding_box
        out[name] = {"type_id": a.type_id, "location": [bb.location.x, bb.location.y, bb.location.z],
                     "extent": [bb.extent.x, bb.extent.y, bb.extent.z]}
        a.destroy()
    json.dump(out, open(os.path.join(ROOT, "configs/obstacle_bbox.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(*(int(x) for x in sys.argv[1:]))
