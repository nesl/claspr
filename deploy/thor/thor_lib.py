"""Helpers for deploy/thor (stdlib only; python>=3.8). Parsers are pure functions so they can be unit-tested off-device.

  python3 thor_lib.py platform                 JSON: board, L4T, JetPack, CUDA, TensorRT, power mode (best effort)
  python3 thor_lib.py disk PATH MIN_GB         exit 1 if PATH is tmpfs/ramfs or has < MIN_GB free
  python3 thor_lib.py sidecar ENGINE K=V ...   write ENGINE.meta.json (TensorRT version etc.)
"""
import json
import os
import re
import shutil
import subprocess
import sys

MIN_FREE_GB = 80
RAM_FS = ("tmpfs", "ramfs", "devtmpfs")
# L4T release -> JetPack family (R36 = JetPack 6.x on Orin, R38 = JetPack 7.x on Thor)
L4T_JETPACK = {"35": "5.x", "36": "6.x", "38": "7.x"}


def parse_nv_tegra_release(text):
    """'# R38 (release), REVISION: 2.0, ...' -> {'release': '38', 'revision': '2.0', 'l4t': '38.2.0', 'jetpack': '7.x'}"""
    m = re.search(r"R(\d+)\s*\(release\),\s*REVISION:\s*([\d.]+)", text or "")
    if not m:
        return {}
    rel, rev = m.group(1), m.group(2)
    return {"release": rel, "revision": rev, "l4t": "%s.%s" % (rel, rev), "jetpack": L4T_JETPACK.get(rel, "unknown")}


def parse_nvpmodel(text):
    """'NV Power Mode: MAXN' (+ id line) -> {'name': 'MAXN', 'id': 0}"""
    name = re.search(r"NV Power Mode:\s*(\S+)", text or "")
    ids = re.findall(r"^\s*(\d+)\s*$", text or "", re.M)
    out = {}
    if name:
        out["name"] = name.group(1)
    if ids:
        out["id"] = int(ids[-1])
    return out


def is_maxn(mode):
    return str(mode.get("name", "")).upper().startswith("MAXN")


def parse_nvcc(text):
    m = re.search(r"release\s+([\d.]+),\s*V([\d.]+)", text or "")
    return {"release": m.group(1), "version": m.group(2)} if m else {}


def mount_fstype(path):
    """Filesystem type of the mount holding PATH (longest matching mount point in /proc/mounts)."""
    path = os.path.realpath(path)
    best, typ = "", "unknown"
    try:
        for line in open("/proc/mounts"):
            f = line.split()
            mp = f[1].replace("\\040", " ")
            if (path == mp or path.startswith(mp.rstrip("/") + "/")) and len(mp) >= len(best):
                best, typ = mp, f[2]
    except OSError:
        pass
    return typ


def existing_parent(path):
    path = os.path.abspath(path)
    while not os.path.exists(path) and path != "/":
        path = os.path.dirname(path)
    return path


def check_disk(path, min_gb=MIN_FREE_GB):
    """-> (ok, message). Never tmpfs; at least min_gb free."""
    p = existing_parent(path)
    typ = mount_fstype(p)
    if typ in RAM_FS:
        return False, "%s is on %s (RAM): volatile, not allowed for THOR_HOME" % (path, typ)
    free = shutil.disk_usage(p).free / 2 ** 30
    if free < min_gb:
        return False, "only %.0f GB free at %s (fs %s); need >= %g GB: set THOR_HOME to a bigger persistent disk (NVMe)" % (free, p, typ, min_gb)
    return True, "%.0f GB free at %s (fs %s)" % (free, p, typ)


def sh(cmd, timeout=20):
    try:
        return subprocess.check_output(cmd, shell=True, stderr=subprocess.STDOUT, timeout=timeout, universal_newlines=True)
    except Exception:
        return ""


def platform_info():
    d = {}
    model = sh("tr -d '\\0' < /proc/device-tree/model 2>/dev/null")
    d["board"] = model.strip() or None
    d["is_thor"] = bool(model and "thor" in model.lower())
    d.update(parse_nv_tegra_release(sh("cat /etc/nv_tegra_release 2>/dev/null")))
    d["jetpack_pkg"] = (sh("dpkg-query -W -f='${Version}' nvidia-jetpack 2>/dev/null").strip() or None)
    d["cuda"] = parse_nvcc(sh("nvcc --version 2>/dev/null || /usr/local/cuda/bin/nvcc --version 2>/dev/null"))
    trt = sh("dpkg-query -W -f='${Version}' tensorrt 2>/dev/null").strip()
    if not trt:
        trt = sh("python3 -c 'import tensorrt;print(tensorrt.__version__)' 2>/dev/null").strip()
    d["tensorrt"] = trt or None
    d["power_mode"] = parse_nvpmodel(sh("nvpmodel -q 2>/dev/null"))
    d["kernel"] = os.uname().release
    return d


def write_sidecar(engine, **kw):
    meta = dict(kw)
    meta["engine"] = os.path.basename(engine)
    meta["engine_bytes"] = os.path.getsize(engine) if os.path.exists(engine) else None
    json.dump(meta, open(engine + ".meta.json", "w"), indent=1, sort_keys=True)
    return meta


def main(argv):
    if len(argv) < 2:
        raise SystemExit(__doc__)
    if argv[1] == "platform":
        print(json.dumps(platform_info(), indent=1))
    elif argv[1] == "disk":
        ok, msg = check_disk(argv[2], float(argv[3]) if len(argv) > 3 else MIN_FREE_GB)
        print(msg)
        sys.exit(0 if ok else 1)
    elif argv[1] == "sidecar":
        print(json.dumps(write_sidecar(argv[2], **dict(a.split("=", 1) for a in argv[3:]))))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv)
