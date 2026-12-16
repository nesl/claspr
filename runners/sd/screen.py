"""best_single_static: screen every single fixed (rung, placement) on the SD scene, pick the best per network condition.

Selection (pure function `select_best`), per network condition (wifi, 5g, dynamic):
  1. lowest collision rate over the screen episodes of that choice (k/n),
  2. then highest mean of the per-episode minimum TTC to the obstacle (None counts as -inf: never reached the obstacle region is not rewarded
     because min TTC is only logged while moving; an episode without a TTC value ranks last),
  3. then lowest mean EMERGENCY time to brake (scoring.py),
  4. then lowest mean uplink bytes to remote placements (cheaper wire),
  5. then (rung, placement) name order, so the result is deterministic.
Output json: {"created", "scene", "reveal_gap_m", "reps", "git", "table": [{choice, net, n, collisions, mean_min_ttc, ...}],
              "choice": {net: {"rung", "placement"}}, "tie_breaks": "..."}.

CLI (live, through the locks): see docs/sd_final_sweep.md. `--fake` runs the whole procedure on the kinematic env.
"""
import json
import math
import os
import time

TIE_BREAKS = "collision rate asc; mean min TTC desc; mean time-to-brake asc; mean uplink bytes asc; name asc"


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def _num(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def summarise(rows):
    """rows: episode dicts with policy-agnostic keys rung, placement, net, collided, min_ttc_obstacle_s, time_to_brake_s, uplink_bytes_remote."""
    cells = {}
    for r in rows:
        cells.setdefault((r["net"], r["rung"], r["placement"]), []).append(r)
    out = []
    for (net, rung, pl), v in sorted(cells.items()):
        out.append({"net": net, "rung": rung, "placement": pl, "n": len(v),
                    "collisions": sum(int(float(r["collided"])) for r in v),
                    "mean_min_ttc": _mean([_num(r.get("min_ttc_obstacle_s")) for r in v]),
                    "mean_time_to_brake_s": _mean([_num(r.get("time_to_brake_s")) for r in v]),
                    "mean_uplink_bytes": _mean([_num(r.get("uplink_bytes_remote")) for r in v])})
    return out


def _key(c):
    ttc = c["mean_min_ttc"]
    ttb = c["mean_time_to_brake_s"]
    up = c["mean_uplink_bytes"]
    return (c["collisions"] / c["n"], -(ttc if ttc is not None else -1e9), ttb if ttb is not None else 1e9,
            up if up is not None else 1e18, c["rung"], c["placement"])


def select_best(table):
    choice = {}
    for net in sorted({c["net"] for c in table}):
        best = min((c for c in table if c["net"] == net), key=_key)
        choice[net] = {"rung": best["rung"], "placement": best["placement"]}
    return choice


def write_selection(path, rows, meta):
    table = summarise(rows)
    sel = dict(meta, table=table, choice=select_best(table), tie_breaks=TIE_BREAKS, created=time.strftime("%Y-%m-%d %H:%M:%S"))
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    json.dump(sel, open(path, "w"), indent=1)
    return sel


def choice_list(cfg, with_optional=False):
    return [(c["rung"], c["placement"]) for c in cfg["screen"]["choices"] if with_optional or not c.get("optional")]


def main(argv=None):
    """python -m runners.sd.screen [run_sweep options]  ==  python -m runners.sd.run_sweep --screen [options]"""
    from runners.sd import run_sweep
    return run_sweep.main(["--screen"] + list(argv if argv is not None else __import__("sys").argv[1:]))


if __name__ == "__main__":
    main()
