"""Plan delta: experiment blocks of docs/plan.md versus the stored snapshot (changed rows only).

Baseline = plan_snapshot_2026-12-15.md (status column as seeded on Dec 15 night). After the 2026-12-16 report the snapshot must be refreshed to the then-current plan:
copy the `| E` rows of docs/plan.md into a new plan_snapshot_<date>.md, keep the 'Last decision ID before this report: D-0xx' line (set to the newest ID), and point SNAP here and in sec_new_decisions.py at it.
"""
import os

from . import util_c as U

HERE = os.path.dirname(os.path.abspath(__file__))
SNAP = os.path.join(HERE, "plan_snapshot_2026-12-15.md")
PLAN = os.path.join(U.ROOT, "docs/plan.md")


def parse_rows(text):
    rows = []
    for l in (text or "").splitlines():
        if l.startswith("| E"):
            c = [x.strip() for x in l.strip().strip("|").split("|")]
            if len(c) >= 3:
                rows.append((c[0], c[1], " | ".join(c[2:])))
    return rows


def diff(old, new):
    o = {(b, c): s for b, c, s in old}
    n = {(b, c): s for b, c, s in new}
    out = []
    for (b, c), s in n.items():
        if (b, c) not in o:
            out.append((b, c, f"NEW: {s}"))
        elif o[(b, c)] != s:
            out.append((b, c, f"{o[(b, c)]} -> {s}"))
    for (b, c), s in o.items():
        if (b, c) not in n:
            out.append((b, c, f"REMOVED (was: {s})"))
    return out


def build(plan_path=None, snap_path=None):
    plan = U.read(plan_path or PLAN)
    snap = U.read(snap_path or SNAP)
    if plan is None:
        return U.not_run("Plan delta (docs/plan.md not found)")
    new = parse_rows(plan)
    old = parse_rows(snap)
    d = diff(old, new) if old else []
    out = [f"Compared with `plan_snapshot_2026-12-15.md` ({len(old)} rows) against `docs/plan.md` ({len(new)} rows)."]
    if not old:
        out.append("No snapshot found: showing the current status only.")
        d = [(b, c, s) for b, c, s in new]
    if d:
        out += ["", "| block | content | status old -> new |", "|---|---|---|"]
        out += [f"| {b} | {c} | {s} |" for b, c, s in sorted(d)]
    else:
        out += ["", "No block changed status since the snapshot."]
    out += ["", "Current status of every block:", "", "| block | content | status |", "|---|---|---|"]
    out += [f"| {b} | {c} | {s} |" for b, c, s in new]
    out += ["", "What slipped: " + U.NARR]
    return "\n".join(out)


if __name__ == "__main__":
    print(build())
