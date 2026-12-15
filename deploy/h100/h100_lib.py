"""Helpers for deploy/h100 shell scripts (stdlib only, python>=3.6).

  python3 h100_lib.py models [--groups core,vlm] [--names a,b] [--tsv]
  python3 h100_lib.py sha256 FILE
  python3 h100_lib.py check-reqs REQFILE [ENV_PIP_FREEZE_FILE]
"""
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def _scalar(v):
    v = v.strip()
    if len(v) >= 2 and v[0] == v[-1] and v[0] in "'\"":
        return v[1:-1]
    if v.lstrip("-").isdigit():
        return int(v)
    return v


def parse_models(path=None):
    """Parse the strict manifest subset: 'models:' then '  - key: v' items with '    key: v' lines."""
    path = path or os.path.join(HERE, "models.yaml")
    items, cur, seen = [], None, False
    for raw in open(path):
        line = raw.split(" #")[0].rstrip() if " #" in raw else raw.rstrip()
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if line.strip() == "models:":
            seen = True
            continue
        if not seen:
            raise ValueError("expected 'models:' first, got %r" % line)
        s = line.strip()
        if s.startswith("- "):
            cur = {}
            items.append(cur)
            s = s[2:]
        if cur is None or ":" not in s:
            raise ValueError("bad line %r" % raw)
        k, v = s.split(":", 1)
        cur[k.strip()] = _scalar(v)
    return items


def select(items, groups=None, names=None):
    out = []
    for m in items:
        if names and m["name"] in names:
            out.append(m)
        elif not names and (not groups or m.get("group", "core") in groups):
            out.append(m)
    missing = set(names or []) - {m["name"] for m in out}
    if missing:
        raise SystemExit("unknown model(s): %s" % ",".join(sorted(missing)))
    return out


def sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def req_pins(path):
    """name(lowercased, _->-) -> version for 'name==version' lines."""
    pins = {}
    for line in open(path):
        line = line.strip()
        if "==" in line and not line.startswith(("#", "-")) and " @ " not in line:
            n, v = line.split("==", 1)
            pins[n.strip().lower().replace("_", "-")] = v.strip()
    return pins


def main(argv):
    if len(argv) < 2:
        raise SystemExit(__doc__)
    cmd = argv[1]
    if cmd == "models":
        groups = names = None
        for i, a in enumerate(argv):
            if a == "--groups":
                groups = set(argv[i + 1].split(","))
            if a == "--names":
                names = set(argv[i + 1].split(","))
        sel = select(parse_models(), groups, names)
        for m in sel:
            f = [m["name"], m["kind"], m.get("group", "core"), str(m.get("size_mb", 0)),
                 m.get("url", m.get("repo", "")), m.get("dest", ""), str(m.get("bytes", "")),
                 m.get("sha256", ""), m.get("revision", ""), m.get("allow", ""), m.get("local_dir", ""),
                 m.get("file", ""), m.get("file_sha256", "")]
            print("\t".join(x if x != "" else "-" for x in f))
    elif cmd == "sha256":
        print(sha256(argv[2]))
    elif cmd == "check-reqs":
        pins = req_pins(argv[2])
        have = req_pins(argv[3])
        bad = [(k, v, have.get(k)) for k, v in pins.items() if have.get(k) != v]
        for k, v, h in bad:
            print("MISMATCH %s want %s have %s" % (k, v, h))
        sys.exit(1 if bad else 0)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv)
