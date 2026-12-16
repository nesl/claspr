"""Shared helpers for the repA report sections (formatting, worktree data roots)."""
import math
import os

WT = os.environ.get("CLASPR_WT", "/home/pragya/claspr-wt")
NARR = "<!-- NARRATIVE -->"
FIGDIR = os.environ.get("MR_FIGDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "summaries", "morning_report_figs"))


def num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) else v


def mean(xs):
    xs = [x for x in xs if x is not None and not math.isinf(x)]
    return sum(xs) / len(xs) if xs else None


def fm(x, d=1):
    return "-" if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))) else "%.*f" % (d, x)


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)
