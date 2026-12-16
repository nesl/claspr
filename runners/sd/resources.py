"""Per-episode resource accounting for the SD policies (written to <episode>/resources.json, summarised in the sweep csv).

Definitions (all from the client side, from infer() calls only: warmup frames, reconnects and loading are excluded):
  uplink_bytes_remote   sum of the framed request sizes (JPEG envelope, bytes on the wire before TCP/IP headers) sent to REMOTE placements
                        (edge_a6000, cloud). Orin requests (local link, LAN) are counted separately as lan_bytes_orin.
  edge_gpu_s            sum over requests to remote placements of the server-reported processing time (receive -> reply: decode, preprocessing,
                        model, NMS), in seconds. This is server BUSY time of the A6000 for this policy, not GPU kernel time; resident idle
                        servers are not charged. cloud requests are charged to the same bucket (cloud_gpu_s separately).
  orin_busy_s           the same for the Orin service (server-reported processing time).
  orin_energy_j         integral of (sum of the three Orin rails - idle) over the episode window, from tegrastats of the service run
                        (runners/sd/orin_energy.py); idle = results/summaries/orin_idle_power.csv `sum` mean (9.61 W). None if the policy did not
                        use the Orin (no service run) or the tegra file was not fetched.
"""
import json
import os

REMOTE_ORDER = ("edge_a6000", "cloud")


def collect(mgr, table):
    """mgr: SwitchManager (slots of TcpBackend). Returns the dict written to resources.json."""
    per = {}
    for key, slot in mgr.slots.items():
        be = getattr(slot, "backend", None) or getattr(slot, "be", None)
        res = getattr(be, "res", None)
        if not res:
            continue
        pl = key.split("@")[1]
        d = per.setdefault(pl, {"n_req": 0, "bytes_up": 0, "bytes_down": 0, "server_ms": 0.0})
        for k in d:
            d[k] += res[k]
    out = {"per_placement": per, "uplink_bytes_remote": 0, "edge_gpu_s": 0.0, "cloud_gpu_s": 0.0, "orin_busy_s": 0.0, "lan_bytes_orin": 0}
    for pl, d in per.items():
        link = table.placements[pl].link if pl in table.placements else "remote"
        if link == "remote":
            out["uplink_bytes_remote"] += d["bytes_up"]
            out["edge_gpu_s" if pl != "cloud" else "cloud_gpu_s"] += d["server_ms"] / 1000.0
        else:
            out["lan_bytes_orin"] += d["bytes_up"]
            out["orin_busy_s"] += d["server_ms"] / 1000.0
    return out


def write(out_dir, res):
    json.dump(res, open(os.path.join(out_dir, "resources.json"), "w"), indent=1)


def read(out_dir):
    p = os.path.join(out_dir, "resources.json")
    return json.load(open(p)) if os.path.exists(p) else None
