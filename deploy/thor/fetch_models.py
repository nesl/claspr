"""Fetch models to a PERSISTENT disk (never tmpfs), resumable, checksum-verified. Reuses the manifest of deploy/h100/models.yaml.
  python deploy/thor/fetch_models.py --names yolo11n,yolo11m,... --models-dir DIR --hf-home DIR [--dry-run]
url models: .pt into DIR (sha256 + size from the manifest). hf models: snapshot_download pinned to the flash revision into HF_HOME
(simlingo: local_dir under DIR). A marker $HF_HOME/.claspr_done_<name>_<rev> skips finished repos."""
import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from deploy.h100 import h100_lib  # noqa: E402
from deploy.thor import thor_lib  # noqa: E402


def refuse_ram(path):
    if thor_lib.mount_fstype(thor_lib.existing_parent(path)) in thor_lib.RAM_FS:
        raise SystemExit("%s is on a RAM filesystem: refusing (volatile)" % path)


def fetch_url(m, models_dir, dry):
    dest = os.path.join(models_dir, m["dest"])
    if os.path.exists(dest) and h100_lib.sha256(dest) == m["sha256"]:
        print("  %s ok" % m["name"])
        return
    print("  %s: %s -> %s" % ("would fetch" if dry else "fetch", m["url"], dest))
    if dry:
        return
    subprocess.check_call(["curl", "-fSL", "-C", "-", "-o", dest + ".part", m["url"]])
    if os.path.getsize(dest + ".part") != m["bytes"] or h100_lib.sha256(dest + ".part") != m["sha256"]:
        raise SystemExit("%s: size/sha256 mismatch" % m["name"])
    os.replace(dest + ".part", dest)


def fetch_hf(m, models_dir, hf_home, dry):
    marker = os.path.join(hf_home, ".claspr_done_%s_%s" % (m["name"], m["revision"][:12]))
    if os.path.exists(marker):
        print("  %s ok (rev %s)" % (m["name"], m["revision"][:8]))
        return
    print("  %s: snapshot_download(%s @ %s) ~%d MB" % ("would fetch" if dry else "fetch", m["repo"], m["revision"][:8], m["size_mb"]))
    if dry:
        return
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    from huggingface_hub import snapshot_download
    kw = dict(repo_id=m["repo"], revision=m["revision"])
    if m.get("allow"):
        kw["allow_patterns"] = m["allow"].split(",")
    if m.get("local_dir"):
        kw["local_dir"] = os.path.join(models_dir, m["local_dir"])
    snapshot_download(**kw)
    if m.get("file") and m.get("file_sha256"):
        if h100_lib.sha256(os.path.join(models_dir, m["local_dir"], m["file"])) != m["file_sha256"]:
            raise SystemExit("%s: checkpoint sha256 mismatch" % m["name"])
    os.makedirs(hf_home, exist_ok=True)
    open(marker, "w").write("ok\n")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", required=True)
    ap.add_argument("--models-dir", required=True)
    ap.add_argument("--hf-home", required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    for p in (a.models_dir, a.hf_home):
        refuse_ram(p)
        if not a.dry_run:
            os.makedirs(p, exist_ok=True)
    for m in h100_lib.select(h100_lib.parse_models(), names=set(a.names.split(","))):
        (fetch_url(m, a.models_dir, a.dry_run) if m["kind"] == "url" else fetch_hf(m, a.models_dir, a.hf_home, a.dry_run))


if __name__ == "__main__":
    main()
