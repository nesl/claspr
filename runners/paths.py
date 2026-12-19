"""Machine-local locations and hosts, from env vars or a KEY=VALUE file (CLASPR_ENV, default ~/.claspr/env)."""
import getpass
import os


def _load(path):
    if os.path.exists(path):
        for ln in open(path):
            k, s, v = ln.strip().partition("=")
            if s and not k.startswith("#"):
                os.environ.setdefault(k, os.path.expandvars(os.path.expanduser(v)))


def _user():
    """The login name; a container with no passwd entry for its uid makes ``getpass.getuser`` raise, so then $USER / $LOGNAME, else the numeric uid."""
    try:
        return getpass.getuser()
    except (KeyError, OSError, ImportError):
        return os.environ.get("USER") or os.environ.get("LOGNAME") or str(os.getuid())


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_load(os.path.expanduser(os.environ.get("CLASPR_ENV", "~/.claspr/env")))
for _k, _v in {"CLASPR_RESULTS": os.path.join(ROOT, "results"), "CLASPR_WT": ROOT + "-wt",
               "CLASPR_SSD": os.path.expanduser("~"), "CLASPR_MODELS": os.path.expanduser("~/claspr_models"), "HF_HOME": os.path.expanduser("~/claspr_hf"),
               "ORIN_HOST": "orin", "ORIN_USER": _user()}.items():
    os.environ.setdefault(_k, _v)
RESULTS, WT, MODELS, HF, SSD = (os.environ[k] for k in ("CLASPR_RESULTS", "CLASPR_WT", "CLASPR_MODELS", "HF_HOME", "CLASPR_SSD"))
ORIN_USER = os.environ["ORIN_USER"]
DATA = os.environ.get("CLASPR_DATA") or "/mnt/ssd/claspr"      # the data disk: pilot runs, banks, media (jobs get it as CLASPR_SSD)
ORIN_SSH = os.environ.get("ORIN_SSH") or ORIN_USER + "@" + os.environ["ORIN_HOST"]
ORIN_HOST = ORIN_SSH.split("@")[-1]
LOG = os.path.join(ROOT, "docs/internal/overnight_log.md")


def expand(o):
    """Expand $VARS in every string of a loaded config."""
    if isinstance(o, dict):
        return {k: expand(v) for k, v in o.items()}
    if isinstance(o, list):
        return [expand(v) for v in o]
    return os.path.expandvars(o) if isinstance(o, str) else o
