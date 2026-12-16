"""Trigger: default time_window_rate vs dnn_era (fixed W=0.5 s, k=2); k/W re-summary headline."""
from . import common as C


def parse_md_table(path, first_col):
    """Rows (list of cells) of the first markdown table whose header starts with first_col."""
    if not path:
        return []
    rows, on = [], False
    for ln in open(path):
        if ln.startswith("|"):
            cells = [c.strip() for c in ln.strip().strip("|").split("|")]
            if cells[0] == first_col:
                on = True
                continue
            if on and not set(cells[0]) <= set("-"):
                rows.append(cells)
        elif on:
            break
    return rows


def kw_headline():
    rs = C.load("trigger_k_resummary.csv")
    out = []
    if not rs:
        return C.md([], []), []
    by = {}
    for r in rs:
        by.setdefault((r["obstacle"], int(float(r["speed_mph"])), r["tier"], r["network"]), {})[(r["k"], r["W_s"])] = r
    pairs = []
    for key, d in sorted(by.items()):
        a, b = d.get(("3", "0.3")), d.get(("2", "0.5"))
        if a and b:
            pairs.append((key, a, b))
    # pool over networks per (obstacle, mph, tier)
    pool = {}
    for key, a, b in pairs:
        pool.setdefault(key[:3], []).append((a, b))
    rows, dd, dc = [], [], []
    for key, v in sorted(pool.items()):
        ra, rb = C.mean([a["brake_rx_m_mean"] for a, _ in v]), C.mean([b["brake_rx_m_mean"] for _, b in v])
        ca, cb = C.mean([a["collided_est_mean"] for a, _ in v]), C.mean([b["collided_est_mean"] for _, b in v])
        pa, pb = C.mean([a["phantom_A_mean"] for a, _ in v]), C.mean([b["phantom_A_mean"] for _, b in v])
        n = int(sum(C.num(a["n"]) or 0 for a, _ in v))
        if ra is not None and rb is not None:
            dd.append(rb - ra)
        if ca is not None and cb is not None:
            dc.append(cb - ca)
        rows.append(["%s %d mph" % (key[0], key[1]), key[2], len(v), n, C.f(ra), C.f(rb), C.f(rb - ra if ra is not None and rb is not None else None),
                     C.f(ca, 2), C.f(cb, 2), C.f(pa, 2), C.f(pb, 2)])
    head = ""
    if dd:
        head = ("**Headline**: over %d scenario x tier groups, (k=2, W=0.5 s) receives the brake on average %+.1f m %s than the logged (k=3, W=0.3 s); "
                "mean change in estimated collision rate %+.2f.\n" % (len(dd), sum(dd) / len(dd), "earlier" if sum(dd) > 0 else "later", sum(dc) / len(dc) if dc else 0))
    return head, rows


def build():
    out = ["## Trigger: time_window_rate (default) vs dnn_era (fixed W=0.5 s, k=2)\n", "### k / W re-summary of the screen2 YOLO runs (offline replay; stop and collision are estimates)\n"]
    head, rows = kw_headline()
    out.append(head or "")
    out.append(C.md(["scenario", "tier", "nets", "n", "brake rx k3/W0.3 (m)", "brake rx k2/W0.5 (m)", "diff (m)", "coll est k3", "coll est k2",
                     "phantom A k3", "phantom A k2"], rows))
    out.append(C.src("trigger_k_resummary.csv") + "\n")
    out.append("### Real Orin foundation-model rungs: dnn_era vs rate-aware (orin_fm_rate.csv)\n")
    rows = [[r["rung"], r["condition"], r["n"], C.kn(int(C.num(r["braked"]) or 0), int(C.num(r["n"]) or 0)), C.kn(int(C.num(r["collided"]) or 0), int(C.num(r["n"]) or 0)),
             C.f(r.get("first_trigger_m")), C.f(r.get("brake_rx_m")), C.f(r.get("stop_m")), C.f(r.get("phantom"), 2), C.f(r.get("W_at_fire_s"), 2),
             C.f(r.get("W_max_s"), 2), C.f(r.get("server_total_p50_ms"), 0)] for r in C.load("orin_fm_rate.csv")]
    out.append(C.md(["rung", "trigger", "n", "braked", "collided", "first trigger (m)", "brake rx (m)", "stop (m)", "phantom", "W at fire (s)", "W max (s)", "server p50 (ms)"], rows))
    out.append("### SB paper cells where both triggers exist (A6000 edge/cloud)\n")
    sb = C.load("sb_paper_cells.csv")
    keys = {}
    for r in sb:
        keys.setdefault((r["rung"], r["obstacle"], r["mph"], r["placement"]), {})[r["condition"]] = r
    rows = []
    for k, d in sorted(keys.items()):
        if len(d) < 2:
            continue
        for cname in ("dnn_era", "rate"):
            r = d.get(cname)
            if r:
                rows.append([k[0], "%s %s mph" % (k[1], k[2]), k[3], cname, r["n"], r["braked"], C.f(r["brake_rx_m"]), C.f(r["stop_m"]),
                             C.f(r["collision"], 2), r["phantom_A"], C.f(r["e2e_p50_ms"], 0)])
    out.append(C.md(["rung", "scenario", "placement", "trigger", "n", "braked", "brake rx (m)", "stop (m)", "collision", "phantom A", "e2e p50 (ms)"], rows))
    out.append("Rows shown only when a cell has both dnn_era and rate runs; other cells are in the FM section.\n")
    out.append("### Phantom check, Grounding DINO tiny, 30 mph pedestrian, edge (phantom_check_gdino.md)\n")
    p = C.find("phantom_check_gdino.md")
    pr = parse_md_table(p, "trigger")
    agg = {}
    for c in pr:
        a = agg.setdefault(c[0], [0, 0, []])
        a[0] += 1
        a[1] += c[5].lower() == "true"
        a[2].append(C.num(c[7]))
    rows = [[t, a[0], C.kn(a[1], a[0]), C.f(C.mean(a[2]), 2)] for t, a in sorted(agg.items())]
    out.append(C.md(["trigger", "runs", "phantom A", "median W (s) mean"], rows))
    out.append(C.src("phantom_check_gdino.md") + "\n")
    out.append(C.NARR + " (reading: does rate-aware W change brake / collision / phantom vs dnn_era; effect size vs n)\n")
    return "\n".join(out)


if __name__ == "__main__":
    print(build())
