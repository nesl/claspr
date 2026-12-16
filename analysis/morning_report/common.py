"""Shared helpers for the morning-report section builders (stdlib only, partial-data safe).

Summary CSVs are looked up in several worktrees; the newest copy of a file wins.
Override with env MR_DIRS (colon separated list of summary directories)."""
import csv
import os

WT = "/home/pragya/claspr-wt"
NYET = "not run yet"
NARR = "<!-- NARRATIVE -->"
_OVERRIDE = None


def set_dirs(dirs):
    """Tests: force the search path (None restores the default)."""
    global _OVERRIDE
    _OVERRIDE = dirs


def summary_dirs():
    if _OVERRIDE is not None:
        return list(_OVERRIDE)
    if os.environ.get("MR_DIRS"):
        return os.environ["MR_DIRS"].split(":")
    names = ["rep", "orin", "sb", "sd", "sbl", "cc", "sl", "sa"]
    return [os.path.join(WT, n, "results", "summaries") for n in names] + ["/home/pragya/claspr/results/summaries"]


def find(name):
    """Path of the newest existing copy of results/summaries/<name>, or None."""
    best = None
    for d in summary_dirs():
        p = os.path.join(d, name)
        if os.path.isfile(p) and (best is None or os.path.getmtime(p) > os.path.getmtime(best)):
            best = p
    return best


def load(name):
    p = find(name)
    if not p:
        return []
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))


def num(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return None if x != x else x


def f(v, d=1):
    x = num(v)
    return "-" if x is None else "%.*f" % (d, x)


def pm(m, s, d=2):
    x, y = num(m), num(s)
    if x is None:
        return "-"
    return "%.*f" % (d, x) if y is None else "%.*f +- %.*f" % (d, x, d, y)


def md(headers, rows):
    """Markdown table; no rows -> a 'not run yet' line."""
    if not rows:
        return "_%s_\n" % NYET
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    for r in rows:
        out.append("| " + " | ".join("-" if c is None or c == "" else str(c) for c in r) + " |")
    return "\n".join(out) + "\n"


def src(name):
    p = find(name)
    return "_source: %s_" % (p if p else name + " (missing)")


def mean(v):
    v = [x for x in (num(a) for a in v) if x is not None]
    return sum(v) / len(v) if v else None


def kn(k, n):
    return "%d/%d" % (k, n)
