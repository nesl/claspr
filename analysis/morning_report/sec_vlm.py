"""VLM efficiency ablation (results/summaries/vlm_ablation.csv/.md from the vlm agent)."""
import glob
import os

from . import util_c as U


def _group(rows):
    key = next((k for k in ("tier", "placement", "device") if rows and k in rows[0]), None)
    if not key:
        return None
    cols = [c for c in rows[0] if c != key and any(U.num(r.get(c)) is not None for r in rows)]
    groups = {}
    for r in rows:
        groups.setdefault(r.get(key, "?"), []).append(r)
    head = f"| {key} | n |" + "".join(f" {c} (mean) |" for c in cols[:8])
    lines = [head, "|" + "---|" * (2 + len(cols[:8]))]
    for g, rs in sorted(groups.items()):
        cells = []
        for c in cols[:8]:
            v = [U.num(r.get(c)) for r in rs if U.num(r.get(c)) is not None]
            cells.append(f"{sum(v) / len(v):.3g}" if v else "-")
        lines.append(f"| {g} | {len(rs)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def build():
    csvp, mdp = U.find("vlm_ablation.csv"), U.find("vlm_ablation.md")
    out = []
    rows = U.read_csv(csvp) if csvp else []
    if not rows and not mdp:
        return U.not_run("VLM efficiency ablation (vlm_ablation.csv/.md absent)")
    out.append(f"Source: `{os.path.basename(csvp)}` ({U.mtime(csvp)}), n = {len(rows)} cells." if csvp else "No csv yet.")
    g = _group(rows) if rows else None
    if g:
        out += ["", "Per tier (means over cells; see the csv for per-cell values):", "", g]
    elif rows:
        out += ["", "Columns: " + ", ".join(rows[0].keys())]
    figs = []
    for r in U.roots():
        figs += glob.glob(os.path.join(r, "results/summaries/*vlm*pareto*.png")) + glob.glob(os.path.join(r, "results/summaries/*pareto*vlm*.png"))
    figs = sorted(set(figs))
    out += ["", "Pareto figure: " + (", ".join(f"`{f}`" for f in figs) if figs else "not produced yet")]
    if figs:
        out.append(f"\n![vlm pareto]({figs[-1]})")
    t = U.read(mdp) if mdp else None
    if t:
        prop = U.pick_sections(t, ["propos", "variant"], 4000)
        out += ["", "Proposed variants (copied from `vlm_ablation.md`):", ""] + (prop or ["_no proposed-variants section in the file yet_"])
    out += ["", U.NARR]
    return "\n".join(out)


if __name__ == "__main__":
    print(build())
