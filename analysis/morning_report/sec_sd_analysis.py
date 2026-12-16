"""SD empirical analysis: sd_empirical.md, sd_hitrate.md/png, Friday sweep config (newest copy in main or any worktree)."""
import os

from . import util_c as U


def _emb(name, kws=None, maxc=5000):
    p = U.find(name)
    if not p:
        return None
    t = U.read(p) or ""
    secs = U.pick_sections(t, kws, maxc) if kws else []
    body = "\n\n".join(secs) if secs else t[:maxc]
    return f"`{name}` ({U.mtime(p)}):\n\n{body}"


def build():
    out = []
    e = _emb("sd_empirical.md")
    out.append(e or U.not_run("SD empirical decision table, arbiter_emp, hit-rate-vs-distance check and verdict (sd_empirical.md)"))
    h = _emb("sd_hitrate.md", maxc=3000)
    out += ["", h or U.not_run("SD hit rate vs distance (sd_hitrate.md)")]
    png = U.find("sd_hitrate.png")
    if png:
        out += ["", f"![sd hitrate]({png})"]
    sweep = U.find("sd_final_sweep.md", "docs")
    cfg = U.find("sd_final_friday.yaml", "configs")
    out += ["", "Friday sweep configuration:"]
    if sweep:
        t = U.read(sweep) or ""
        out += [f"`docs/sd_final_sweep.md` ({U.mtime(sweep)}): {U.title_of(t)}", "", U.first_para(t, 1200)]
    if cfg:
        t = U.read(cfg) or ""
        out += ["", f"`configs/sd_final_friday.yaml` ({U.mtime(cfg)}), first lines:", "", "```", "\n".join(t.splitlines()[:25]), "```"]
    if not sweep and not cfg:
        out.append(U.not_run("Friday sweep config summary"))
    out += ["", U.NARR]
    return "\n".join(out)


if __name__ == "__main__":
    print(build())
