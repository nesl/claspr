"""New decisions: D-0xx entries of docs/decision_log.md added since the previous report (snapshot gives the last old ID)."""
import os
import re

from . import util_c as U

LOGP = os.path.join(U.ROOT, "docs/decision_log.md")
SNAP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plan_snapshot_2026-12-15.md")


def parse(text):
    ents = []
    for l in (text or "").splitlines():
        m = re.match(r"^\|?\s*(D-(\d+))\s*\|(.*?)\|?\s*$", l)
        if m:
            c = [x.strip() for x in m.group(3).split("|")]
            ents.append((int(m.group(2)), m.group(1), c))
    return ents


def last_old(snap_text):
    m = re.search(r"Last decision ID before this report: D-(\d+)", snap_text or "")
    return int(m.group(1)) if m else 23


def build(log_path=None, snap_path=None):
    t = U.read(log_path or LOGP)
    if t is None:
        return U.not_run("New decisions (docs/decision_log.md not found)")
    lo = last_old(U.read(snap_path or SNAP))
    new = [e for e in parse(t) if e[0] > lo]
    if not new:
        return f"_No decisions after D-{lo:03d} yet._"
    out = [f"{len(new)} decisions since D-{lo:03d} (from `docs/decision_log.md`):", ""]
    for n, i, c in new:
        date = c[0] if c else ""
        dec = c[1] if len(c) > 1 else ""
        why = c[2] if len(c) > 2 else ""
        ev = c[3] if len(c) > 3 else ""
        st = c[4] if len(c) > 4 else ""
        out.append(f"- **{i}** ({date}, {st}): {dec} _Why:_ {why} _Evidence:_ {ev}")
    out += ["", U.NARR]
    return "\n".join(out)


if __name__ == "__main__":
    print(build())
