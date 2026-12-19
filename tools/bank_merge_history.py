"""Merge a history-only dump into a v1 frame bank without touching the v1 bank.

    python tools/bank_merge_history.py --v1 <v1 bank> --history <history bank> --out <merged bank>

``--history`` is the output of ``dump_bank --history N --history-only``: a bank folder with only ``history_only`` frames (a CARLA re-render is
not byte-identical, so the scored frames always come from the v1 run). The merge copies the v1 bank to ``--out`` byte for byte (every v1 file keeps its
sha256), then appends: the history PNGs (and ``seg/`` files), the history frames to each pilot's ``manifest.json`` (after the v1 frames, v1 entries
unchanged), the history rows to ``bank.jsonl`` (v1 lines first, verbatim) and their entries to each ``lanes_px.json``. It writes ``SHA256SUMS.json``:
``{"files": {relative path: sha256}, "v1_files_changed_by_append": [...], "history_files": [...]}``, and refuses if a v1 file other than those three
index files differs after the copy, if a history frame has no PNG, or if a history frame's id is already in the v1 bank.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pilots.bank_rows import bank_rows, frame_id  # noqa: E402

INDEX_FILES = ("manifest.json", "bank.jsonl", "lanes_px.json")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def walk(root):
    return sorted(os.path.relpath(os.path.join(d, f), root) for d, _, fs in os.walk(root) for f in fs)


def merge(v1, history, out, hazard=None, by_time=None):
    """Build ``out``; returns ``{pilots: n history frames}``. ``hazard`` / ``by_time`` default to pilots.fm_offline's tables (for the group of a row)."""
    if hazard is None:
        from pilots.fm_offline import CONTROL_VARIANT, HAZARD
        hazard, by_time = HAZARD, lambda pilot: pilot not in CONTROL_VARIANT
    if os.path.exists(out):
        raise SystemExit("%s exists: merge into a new folder" % out)
    shutil.copytree(v1, out)
    added, rows = {}, []
    for pilot in sorted(d for d in os.listdir(history) if os.path.exists(os.path.join(history, d, "manifest.json"))):
        hman = os.path.join(history, pilot, "manifest.json")
        hdata = json.load(open(hman))
        frames = [f for f in hdata["frames"] if f.get("history_only")]
        if len(frames) != len(hdata["frames"]):
            raise SystemExit("%s holds scored frames: it is not a --history-only dump" % hman)
        vman = os.path.join(out, pilot, "manifest.json")
        vdata = json.load(open(vman))
        taken = {frame_id(pilot, f) for f in vdata["frames"]}
        for f in frames:
            if frame_id(pilot, f) in taken:
                raise SystemExit("%s: %s is already in the v1 bank" % (pilot, frame_id(pilot, f)))
            src = os.path.join(history, pilot, f["file"])
            if not os.path.exists(src):
                raise SystemExit("%s: history frame %s has no PNG" % (pilot, f["file"]))
            shutil.copy2(src, os.path.join(out, pilot, f["file"]))
            seg = os.path.join(history, pilot, "seg", f["file"][:-4] + ".npz")
            if os.path.exists(seg):
                os.makedirs(os.path.join(out, pilot, "seg"), exist_ok=True)
                shutil.copy2(seg, os.path.join(out, pilot, "seg", os.path.basename(seg)))
        vdata["frames"] = sorted(vdata["frames"] + frames, key=lambda f: (f["level"], f["seed"], f["variant"], f["k"], f.get("history_j", 0)))
        known = {(r["level"], r["variant"], r["seed"]) for r in vdata["runs"]}
        vdata["runs"] += [r for r in hdata["runs"] if (r["level"], r["variant"], r["seed"]) not in known]
        vdata["history"] = {"n_frames": len(frames), "step_s": hdata["runs"][0].get("history", {}).get("step_s") if hdata["runs"] else None}
        json.dump(vdata, open(vman + ".tmp", "w"), indent=1)
        os.replace(vman + ".tmp", vman)
        rows += bank_rows(hman, pilot, hazard[pilot], by_time=by_time(pilot))
        lanes_path = os.path.join(out, pilot, "lanes_px.json")
        lanes = json.load(open(lanes_path)) if os.path.exists(lanes_path) else {}
        lanes.update({frame_id(pilot, f): f["lanes_px"] for f in frames if f.get("lanes_px")})
        json.dump(lanes, open(lanes_path, "w"))
        added[pilot] = len(frames)
    with open(os.path.join(out, "bank.jsonl"), "a") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in rows)
    return added


def write_sums(v1, out):
    """Verify the v1 files and write ``SHA256SUMS.json`` into ``out``."""
    v1_files = walk(v1)
    sums = {p: sha256(os.path.join(out, p)) for p in walk(out) if p != "SHA256SUMS.json"}
    changed = []
    for p in v1_files:
        if sha256(os.path.join(v1, p)) != sums[p]:
            if os.path.basename(p) not in INDEX_FILES:
                raise SystemExit("%s changed in the merge: the v1 bank must stay untouched" % p)
            changed.append(p)
    v1_lines = open(os.path.join(v1, "bank.jsonl")).read() if os.path.exists(os.path.join(v1, "bank.jsonl")) else ""
    if not open(os.path.join(out, "bank.jsonl")).read().startswith(v1_lines):
        raise SystemExit("bank.jsonl: the v1 lines are not a verbatim prefix")
    doc = {"files": sums, "v1_files_changed_by_append": changed, "history_files": [p for p in sums if p not in set(v1_files)]}
    json.dump(doc, open(os.path.join(out, "SHA256SUMS.json"), "w"), indent=1)
    return doc


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--v1", required=True)
    ap.add_argument("--history", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    added = merge(a.v1, a.history, a.out)
    doc = write_sums(a.v1, a.out)
    print("history frames added: %s; %d files hashed, %d history files" % (added, len(doc["files"]), len(doc["history_files"])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
