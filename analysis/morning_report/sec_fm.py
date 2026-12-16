"""Foundation-model rungs in SB (YOLO-World, Grounding DINO tiny, Qwen): edge / cloud / real Orin, phantom totals, SB_long."""
from . import common as C

PAPER = ["yoloworld", "gdino_tiny", "qwen7b_decision"]


def paper_rows():
    rs = C.load("sb_paper_cells.csv")
    order = {r: i for i, r in enumerate(PAPER)}
    rs.sort(key=lambda r: (order.get(r["rung"], 9), r["obstacle"] != "car", C.num(r["mph"]) or 0, r["placement"], r["condition"]))
    return [[r["rung"], "%s %s mph" % (r["obstacle"], r["mph"]), r["placement"], r["condition"], r["n"], r["braked"], C.f(r["brake_rx_m"]),
             C.f(r["stop_m"]), C.f(r["collision"], 2), r["phantom_A"], C.f(r["e2e_p50_ms"], 0)] for r in rs]


def other_rungs():
    """Rungs present in fm_rungs_sb.csv but not in the paper-cell table (e.g. qwen3b_grounding)."""
    out = []
    for r in C.load("fm_rungs_sb.csv"):
        if r["rung"] in PAPER:
            continue
        out.append([r["rung"], "%s %s mph" % (r["obstacle"], r["speed_mph"]), "%s/%s" % (r["tier"], r["network"]), r["n"],
                    C.f(r.get("first_detection_distance_m_mean")), C.f(r.get("brake_received_distance_m_mean")), C.f(r.get("stop_distance_m_mean")),
                    C.f(r.get("collided_mean"), 2), C.f(r.get("e2e_ms_p50_mean"), 0)])
    return out


def orin_rows():
    return [[r["rung"], r["tier"], r["n"], C.f(r.get("braked"), 2), C.f(r.get("phantom"), 2), C.f(r.get("first_det_m")), C.f(r.get("brake_rx_m")),
             C.f(r.get("stop_m")), C.f(r.get("collided"), 2), C.f(r.get("e2e_p50_ms"), 0), C.f(r.get("total_p50"), 0), C.f(r.get("power_w"), 1)]
            for r in C.load("orin_fm_sb.csv")]


def phantom_totals():
    rs = C.load("phantom_brake_runs.csv")
    g = {}
    for r in rs:
        if C.num(r.get("braked")) != 1:
            continue
        a = g.setdefault((r["model"], r["obstacle"]), [0, 0, 0, C.num(r.get("r50_m"))])
        a[0] += 1
        a[1] += int(C.num(r.get("phantom_A")) or 0)
        a[2] += int(C.num(r.get("phantom_B")) or 0)
    return [[m, o, C.kn(a[1], a[0]), C.kn(a[2], a[0]), C.f(a[3], 0)] for (m, o), a in sorted(g.items())]


def build():
    out = ["## Foundation-model rungs in SB\n", "### Edge / cloud (A6000), paper cells (target 5 reps; per-cell n shown)\n"]
    out.append(C.md(["rung", "scenario", "placement", "trigger", "n", "braked", "brake rx (m)", "stop (m)", "collision", "phantom A", "e2e p50 (ms)"], paper_rows()))
    out.append(C.src("sb_paper_cells.csv") + "\n")
    o = other_rungs()
    if o:
        out.append("### Other FM rungs (fm_rungs_sb.csv)\n")
        out.append(C.md(["rung", "scenario", "tier/net", "n", "first det (m)", "brake rx (m)", "stop (m)", "collided", "e2e p50 (ms)"], o))
    out.append("### Real Orin vs edge (orin_fm_sb.csv; braked/collided are fractions)\n")
    out.append(C.md(["rung", "tier", "n", "braked", "phantom", "first det (m)", "brake rx (m)", "stop (m)", "collided", "e2e p50 (ms)", "server p50 (ms)", "power W"], orin_rows()))
    out.append(C.src("orin_fm_sb.csv") + "\n")
    out.append("### Phantom totals: rung x obstacle (braked runs; rule A = unmatched firing frame, rule B = A or far beyond r50)\n")
    out.append(C.md(["model", "obstacle", "phantom A k/n", "phantom B k/n", "r50 (m)"], phantom_totals()))
    out.append(C.src("phantom_brake_runs.csv") + "\n")
    out.append("### SB_long (400 m straight, 3 reps per rung)\n")
    rows = [[r["rung"], r["n"], r["braked"], C.f(r["first_det_m"]), C.f(r["brake_rx_m"]), C.f(r["stop_m"]), C.f(r["collision"], 2), r["phantom_A"] or "-", r["phantom_B"] or "-",
             C.f(r["e2e_p50"], 0)] for r in C.load("sb_long.csv")]
    out.append(C.md(["rung", "n", "braked", "first det (m)", "brake rx (m)", "stop (m)", "collision", "phantom A", "phantom B", "e2e p50 (ms)"], rows))
    out.append(C.src("sb_long.csv") + "\n")
    out.append(C.NARR + " (reading: which FM rungs brake in time, where the phantom rate is high, edge vs cloud vs Orin)\n")
    return "\n".join(out)


if __name__ == "__main__":
    print(build())
