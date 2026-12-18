"""Record a person's visual QA of a frame bank in its dump_bank manifest.

    python tools/visual_qa.py --manifest <bank>/<pilot>/manifest.json --status ok|notes|fail --notes TEXT --by NAME [--sheet FILE ...]
    python tools/visual_qa.py --manifest <bank>/<pilot>/manifest.json --merge-sidecar

Writes ``visual_qa: {status, notes, by, time, sheet}`` into the manifest (``sheet``: the contact sheets looked at, default every
``contact_*.jpg`` next to the manifest). If the manifest does not exist yet, the sign-off goes to ``visual_qa.json`` in the same folder;
``--merge-sidecar`` (run at the end of a bank job) copies it into the manifest once the manifest is there, and does nothing otherwise
or when the manifest was already signed. The FM/det scoring check (``pilots.fm_offline --check-bank``) refuses a bank whose pilots are not ``ok``.
"""
import argparse
import glob
import json
import os
import sys
import time

STATUSES = ("ok", "notes", "fail")
SIDECAR = "visual_qa.json"


def sidecar_path(manifest):
    return os.path.join(os.path.dirname(os.path.abspath(manifest)), SIDECAR)


def signoff(manifest, status, notes, by, sheet=None, now=None):
    """Write the sign-off into the manifest, or into the sidecar when the manifest is not there yet. Returns the file written."""
    if status not in STATUSES:
        raise ValueError("status must be one of %s" % ", ".join(STATUSES))
    if sheet is None:
        sheet = sorted(os.path.basename(p) for p in glob.glob(os.path.join(os.path.dirname(os.path.abspath(manifest)), "contact_*.jpg")))
    qa = {"status": status, "notes": notes, "by": by, "time": now or time.strftime("%Y-%m-%dT%H:%M:%S"), "sheet": sheet}
    if not os.path.exists(manifest):
        os.makedirs(os.path.dirname(sidecar_path(manifest)), exist_ok=True)
        with open(sidecar_path(manifest), "w") as f:
            json.dump(qa, f, indent=1)
        return sidecar_path(manifest)
    data = json.load(open(manifest))
    data["visual_qa"] = qa
    with open(manifest, "w") as f:
        json.dump(data, f, indent=1)
    return manifest


def merge_sidecar(manifest):
    """Copy a pending sidecar into a manifest that has no visual_qa yet. True if it merged."""
    side = sidecar_path(manifest)
    if not (os.path.exists(manifest) and os.path.exists(side)):
        return False
    data = json.load(open(manifest))
    if "visual_qa" in data:
        return False
    data["visual_qa"] = json.load(open(side))
    with open(manifest, "w") as f:
        json.dump(data, f, indent=1)
    return True


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--status", choices=STATUSES)
    ap.add_argument("--notes", default="")
    ap.add_argument("--by")
    ap.add_argument("--sheet", action="append")
    ap.add_argument("--merge-sidecar", action="store_true")
    a = ap.parse_args(argv)
    if a.merge_sidecar:
        print("merged" if merge_sidecar(a.manifest) else "nothing to merge")
        return 0
    if not a.status or not a.by:
        ap.error("--status and --by are required")
    print("wrote", signoff(a.manifest, a.status, a.notes, a.by, a.sheet))
    return 0


if __name__ == "__main__":
    sys.exit(main())
