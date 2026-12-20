#!/usr/bin/env python3
"""qrun: a job queue that keeps a device busy without an agent session (python stdlib only, no root).

    qrun add [--lane gpu0|gpu1|cpu] [--timed yes|no] [--max-runtime 2h] [--name N] SCRIPT|-   queue a shell script
    qrun ls | status | tick [--force] | release | install-cron [--print]

Queue: $QRUN_HOME (default ~/claspr_queue) with pending/ running/ done/ failed/ logs/ and status.txt. A job is a shell file
``NN_<lane>_<name>.sh`` whose header comments say ``# lane: gpu0``, ``# timed: yes`` and ``# max_runtime: 2h`` (the header
wins over the file name; defaults: lane from the name, timed no, max runtime 4 h).

Dependencies: ``qrun add --after NAME`` (repeatable; header ``# after: NAME``) keeps a job pending until a job of that name (``NN_lane_NAME``, or the
bare ``NAME``, or the whole file name) is in done/; a dependency that is in failed/ is never met (status.txt says ``blocked``).
``--after-any NAME`` (header ``# after_any:``) is for a job that only wants to run later, not on the other's outputs: it starts once
that job has ended either way, so a failed upstream job does not block it (a job with no declared dependency never waits for anything).
``--when-exists PATH`` (header ``# when_exists: PATH``, ~ and $VARS expanded) waits until the path exists. A waiting job is skipped, not a
barrier (later ready jobs start), does not count as queued work for the lane or the stall check, and shows as ``waiting=N`` in status.txt.

``release`` marks the pending jobs whose ``--after`` job failed as failed (moved to failed/, a line in their log): they can never run, and left
pending they only show as blocked. tools/guard.sh runs it every 5 minutes. A job that only wants to run later takes ``--after-any`` instead.

``tick`` (a user crontab line every 5 minutes, see install-cron; flock'd so ticks never overlap) does, in order:
  1. reaps finished jobs into done/ (exit 0) or failed/, and kills and fails a job past its max runtime, and a GPU job whose
     GPU stays under 5 % for 15 minutes ($QRUN_GPU_IDLE_S, 0 = off; ``# idle_ok: yes`` exempts): its process group is killed
     and it lands in failed/ as FAILED_STALLED_<job> (log copied, a line in status.txt);
  2. per GPU lane: starts the next pending job (lowest NN) only when no job of ours runs on the lane and the GPU has been
     below 10 % utilisation for 15 minutes, except straight after a job of ours ended there: then the next one starts at the
     next tick if the GPU is under 10 % with no foreign process on it (the 15 minutes are for GPUs others were using); a timed job also needs no foreign process on that GPU, and while it runs
     nothing else starts on the lane (one job per lane, so timed jobs are exclusive by construction). A Jetson has no
     per-process view: there a timed job needs no other qrun job running anywhere and $QRUN_ORIN_LOCK
     (/tmp/claspr_orin.lock, the lock runners/orinlock.sh takes) free, besides the idle GPU;
  3. cpu lane: starts pending jobs while fewer than $QRUN_CPU_JOBS (default 2) run; a timed cpu job needs the cpu lane
     empty and holds the others back while it runs;
  4. writes status.txt, one line per lane: job, GPU utilisation, queue depth, time of the last change.
GPU utilisation is nvidia-smi's, or tegrastats' GR3D_FREQ when nvidia-smi gives no number (a Jetson's says [N/A]); an
unreadable GPU never starts anything and status.txt says WARN=util-unreadable when work is waiting on it. ``tick --force``
starts the next job on a lane that is idle now without waiting the 15 minutes. Jobs run
detached (setsid) with QRUN_LANE and CUDA_VISIBLE_DEVICES set, their output in logs/<job>.log.

A job counts as done only when its exit code is 0 and it passes two checks; otherwise it goes to failed/ (its logs stay) and
its .meta gets ``"status": "exit=0 verdict=FAILED:..."`` (a passing job gets ``exit=0 verdict=OK``):
  * outputs: every header ``# output: PATH`` (may repeat; PATH may hold $VARS, expanded from the job's environment, and globs incl. **)
    must match at least one file that has rows: non-empty and, for .csv/.jsonl/.json (a list), at least one data row beyond a
    header line (.json: a non-empty list); any other file just needs size > 0. Else ``FAILED:output-missing PATH``.
    A path with a $VAR the job's environment does not define counts as missing.
  * traceback: the job's own log (logs/<job>.log) has no ``Traceback (most recent call last)``. Else ``FAILED:traceback``.
    A job that handles tracebacks itself says ``# allow_traceback: yes``. A job with no ``# output:`` header gets only this check.
"""
import argparse
import fcntl
import glob
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stall_check

HOME = os.path.expanduser(os.environ.get("QRUN_HOME", "~/claspr_queue"))
DEFAULT_SSD = "/mnt/ssd/claspr"
GPU_LANES = ("gpu0", "gpu1")
LANES = GPU_LANES + ("cpu",)
ORIN_LOCK = os.environ.get("QRUN_ORIN_LOCK", "/tmp/claspr_orin.lock")
BUSY_PCT = 10          # below this a GPU counts as idle
IDLE_S = 15 * 60       # ... for this long before a job starts
DEFAULT_MAX_S = 4 * 3600
KILL_GRACE_S = 10
GPU_IDLE_PCT = 5       # a running GPU job below this ...
GPU_IDLE_S = 15 * 60   # ... for this long is stalled (``$QRUN_GPU_IDLE_S`` overrides, 0 disables; ``# idle_ok: yes`` exempts)


# ---------------------------------------------------------------- GPU sources
def parse_smi_util(text):
    """``nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits`` -> [util per GPU]."""
    return [int(x) for x in re.findall(r"^\s*(\d+)\s*$", text, re.M)]


def parse_tegrastats(line):
    """The GR3D_FREQ percentage of a tegrastats line, or None."""
    m = re.search(r"GR3D_FREQ (\d+)%", line)
    return int(m.group(1)) if m else None


def parse_compute_apps(apps, gpus):
    """``--query-compute-apps=pid,gpu_uuid`` and ``--query-gpu=index,uuid`` outputs -> {gpu index: [pids]}."""
    index = {uuid.strip(): int(i) for i, uuid in (ln.split(",") for ln in gpus.strip().splitlines() if "," in ln)}
    out = {}
    for ln in apps.strip().splitlines():
        if "," in ln:
            pid, uuid = (x.strip() for x in ln.split(","))
            out.setdefault(index.get(uuid), []).append(int(pid))
    return out


def _run(cmd, timeout=10):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None


class Gpus:
    """Utilisation and foreign processes of this machine's GPUs. A source returns None when it cannot tell."""

    @property
    def jetson(self):
        """True on a machine with tegrastats whose nvidia-smi, if any, gives no utilisation number (a Jetson reports
        ``[N/A]``): one GPU, no per-process view."""
        if shutil.which("tegrastats") is None:
            return False
        return not parse_smi_util(_run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"]) or "")

    def util(self, lane):
        i = GPU_LANES.index(lane)
        utils = parse_smi_util(_run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"]) or "")
        if utils:
            return utils[i] if i < len(utils) else None
        if i == 0 and shutil.which("tegrastats"):   # a Jetson: no nvidia-smi, or one that says [N/A]
            p = subprocess.Popen(["tegrastats", "--interval", "500"], stdout=subprocess.PIPE, text=True)
            try:
                return parse_tegrastats(p.stdout.readline())
            finally:
                p.terminate()
        return None

    def foreign(self, lane, our_sids):
        """True when a compute process that is not in one of our jobs' sessions uses this GPU (None: cannot tell).

        On a Jetson it is whether the Orin lock is held by anyone.
        """
        if self.jetson:
            return _lock_held(ORIN_LOCK)
        apps = _run(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid", "--format=csv,noheader"])
        gpus = _run(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"])
        if apps is None or gpus is None:
            return None
        pids = parse_compute_apps(apps, gpus).get(GPU_LANES.index(lane), [])
        return any(_sid(p) not in our_sids for p in pids)


def _lock_held(path):
    """True when some process has the lock file open (``fuser``); a missing file or missing fuser is None / free."""
    if not os.path.exists(path):
        return False
    try:
        return subprocess.run(["fuser", path], capture_output=True, timeout=10).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return None


def _sid(pid):
    try:
        return os.getsid(pid)
    except OSError:
        return None


# ---------------------------------------------------------------- jobs
def seconds(text):
    """``90``, ``90s``, ``45m``, ``2h`` -> seconds."""
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([smh]?)\s*", str(text))
    if not m:
        raise ValueError("bad duration {!r}".format(text))
    return float(m.group(1)) * {"": 1, "s": 1, "m": 60, "h": 3600}[m.group(2)]


def read_header(path):
    """``{lane, timed, max_s}`` of a job file: its ``# key: value`` comments, else its name, else the defaults."""
    name = os.path.basename(path)
    meta = {"lane": None, "timed": False, "carla": False, "idle_ok": False, "max_s": DEFAULT_MAX_S, "after": [], "after_any": [], "when_exists": []}
    for line in open(path):
        m = re.match(r"#\s*(lane|timed|carla|idle_ok|max_runtime|after|after_any|when_exists)\s*:\s*(\S+)", line)
        if m:
            key, val = m.groups()
            if key in ("after", "after_any", "when_exists"):
                meta[key].append(val)
                continue
            meta["max_s" if key == "max_runtime" else key] = (
                val if key == "lane" else seconds(val) if key == "max_runtime" else val.lower() in ("yes", "true", "1"))
    if meta["lane"] is None:
        m = re.match(r"\d+_(gpu\d|cpu)_", name)
        meta["lane"] = m.group(1) if m else "cpu"
    if meta["lane"] not in LANES:
        raise ValueError("{}: unknown lane {!r}".format(name, meta["lane"]))
    return meta


def read_checks(path):
    """``(outputs, allow_traceback)`` of a job file: its ``# output: PATH`` lines and ``# allow_traceback: yes`` flag."""
    outputs, allow = [], False
    for line in open(path):
        m = re.match(r"#\s*(output|allow_traceback)\s*:\s*(.*?)\s*$", line)
        if m and m.group(1) == "output" and m.group(2):
            outputs.append(m.group(2))
        elif m and m.group(1) == "allow_traceback":
            allow = m.group(2).lower() in ("yes", "true", "1")
    return outputs, allow


def has_rows(path):
    """True when ``path`` is non-empty and, for .csv/.jsonl/.json, holds a data row beyond the header (.json: a non-empty list)."""
    try:
        if os.path.getsize(path) == 0:
            return False
        ext = os.path.splitext(path)[1].lower()
        if ext == ".csv":
            with open(path, errors="replace") as fh:
                return sum(1 for ln in fh if ln.strip()) >= 2
        if ext == ".jsonl":
            with open(path, errors="replace") as fh:
                return any(ln.strip() for ln in fh)
        if ext == ".json":
            with open(path) as fh:
                data = json.load(fh)
            return bool(data) if isinstance(data, (list, dict)) else True
        return True
    except (OSError, ValueError):
        return False


def verdict(script, log, env):
    """None when a finished job passes the output and traceback checks, else the reason (``output-missing PATH``, ``traceback``)."""
    outputs, allow = read_checks(script)
    for out in outputs:
        pattern = _expand(out, env)
        if pattern is None or not any(has_rows(f) for f in glob.glob(pattern, recursive=True)):
            return "output-missing " + out
    if not allow and os.path.exists(log):
        with open(log, errors="replace") as fh:
            if any("Traceback (most recent call last)" in ln for ln in fh):
                return "traceback"
    return None


def _expand(path, env):
    """``path`` with $VAR / ${VAR} taken from ``env`` and ~ expanded; None when a variable is not defined."""
    names = [m.group(1) or m.group(2) for m in re.finditer(r"\$(?:\{(\w+)\}|(\w+))", path)]
    if any(n not in env for n in names):
        return None
    return os.path.expanduser(re.sub(r"\$(?:\{(\w+)\}|(\w+))", lambda m: env[m.group(1) or m.group(2)], path))


class Queue:
    def __init__(self, home=None, gpus=None, now=time.time, idle_s=IDLE_S, cpu_jobs=None, force=False):
        self.home, self.gpus, self.now, self.idle_s, self.force = home or HOME, gpus or Gpus(), now, idle_s, force
        self.cpu_jobs = cpu_jobs or int(os.environ.get("QRUN_CPU_JOBS", 2))
        for d in ("pending", "running", "done", "failed", "logs"):
            os.makedirs(os.path.join(self.home, d), exist_ok=True)
        self._state_path = os.path.join(self.home, "state.json")
        try:
            self.state = json.load(open(self._state_path))
        except (OSError, ValueError):
            self.state = {}
        self.state.setdefault("idle", {})
        self.state.setdefault("own_done", {})   # lane -> when a job of ours last ended there and nothing foreign has used it since
        self.state.setdefault("changed", {})
        self.stall = None

    def path(self, *parts):
        return os.path.join(self.home, *parts)

    def pending(self, lane):
        out = []
        for f in sorted(os.listdir(self.path("pending")), key=order):
            if f.endswith(".sh") and read_header(self.path("pending", f))["lane"] == lane:
                out.append(f)
        return out

    def _job_state(self, dep):
        """'done', 'failed' or None for the job a ``--after`` names (``NN_lane_NAME``, ``NAME`` or ``NN_lane_NAME.sh``)."""
        want = re.sub(r"\.sh$", "", dep)
        for state in ("done", "failed"):
            for f in os.listdir(self.path(state)):
                if f.endswith(".sh") and (f[:-3] == want or re.fullmatch(r"(?:FAILED_STALLED_)?\d+_(?:gpu\d|cpu)_" + re.escape(want), f[:-3])):
                    return state
        return None

    def waiting_on(self, fname):
        """What a pending job still waits for: a list of strings (empty: it is ready); ``blocked: ...`` when a dependency failed."""
        meta = read_header(self.path("pending", fname))
        out = []
        for dep in meta["after"]:
            state = self._job_state(dep)
            if state != "done":
                out.append(("blocked: " if state == "failed" else "after ") + dep)
        out += ["after_any " + dep for dep in meta["after_any"] if self._job_state(dep) is None]
        out += ["when_exists " + p for p in meta["when_exists"] if not os.path.exists(os.path.expandvars(os.path.expanduser(p)))]
        return out

    def ready(self, lane):
        """The pending jobs of a lane that wait for nothing, in queue order: what starts, what counts as queued work and what the stall check sees."""
        return [f for f in self.pending(lane) if not self.waiting_on(f)]

    def running(self):
        """``[(name, meta)]`` of the jobs that were started and not yet reaped."""
        out = []
        for f in sorted(os.listdir(self.path("running")), key=order):
            meta = _read_json(self.path("running", f)) if f.endswith(".meta") else None
            if meta:
                out.append((f[:-5], meta))
        return out

    def _changed(self, lane):
        self.state["changed"][lane] = self.now()

    # -- add
    def add(self, text, lane=None, timed=None, max_runtime=None, name="job", after=None, when_exists=None, after_any=None):
        """Queue a script. Its own ``# lane/# timed/# max_runtime`` header is kept; a flag (not None) overrides it. ``after`` and ``when_exists``
        (lists, added to the script's own ``# after:`` / ``# when_exists:`` lines) make it wait."""
        declared = dict(re.findall(r"^#\s*(lane|timed|max_runtime)\s*:\s*(\S+)", text, re.M))
        after = list(re.findall(r"^#\s*after\s*:\s*(\S+)", text, re.M)) + list(after or [])
        when_exists = list(re.findall(r"^#\s*when_exists\s*:\s*(\S+)", text, re.M)) + list(when_exists or [])
        after_any = list(re.findall(r"^#\s*after_any\s*:\s*(\S+)", text, re.M)) + list(after_any or [])
        lane = lane or declared.get("lane", "gpu0")
        timed = timed if timed is not None else declared.get("timed", "no").lower() in ("yes", "true", "1")
        max_runtime = max_runtime or declared.get("max_runtime", "4h")
        seconds(max_runtime)
        if lane not in LANES:
            raise ValueError("unknown lane {!r}".format(lane))
        taken = [int(m.group(1)) for d in ("pending", "running", "done", "failed") for f in os.listdir(self.path(d))
                 for m in [re.match(r"(\d+)_", f)] if m]
        fname = "{:02d}_{}_{}.sh".format(max(taken, default=0) + 1, lane, re.sub(r"\W+", "_", name))
        body = "".join(l for l in text.splitlines(True) if not re.match(r"#\s*(lane|timed|max_runtime|after|after_any|when_exists)\s*:", l))
        head = "#!/usr/bin/env bash\n# lane: {}\n# timed: {}\n# max_runtime: {}\n".format(lane, "yes" if timed else "no", max_runtime)
        head += "".join("# after: {}\n".format(d) for d in after) + "".join("# after_any: {}\n".format(d) for d in after_any) + "".join("# when_exists: {}\n".format(p) for p in when_exists)
        with open(self.path("pending", fname), "w") as fh:
            fh.write(head + (body[body.index("\n") + 1:] if body.startswith("#!") else body))
        return fname

    # -- tick
    def release_blocked(self):
        """Mark every pending job whose ``--after`` job failed as failed (moved to failed/, a line in its log): it can never run, and left pending it only shows as blocked.
        Repeats until nothing more is released (a job may wait on one just released). Returns the released job names."""
        released = []
        while True:
            hit = None
            for f in sorted(os.listdir(self.path("pending")), key=order):
                blocked = [w for w in self.waiting_on(f) if w.startswith("blocked: ")] if f.endswith(".sh") else []
                if blocked:
                    hit = (f, blocked[0][len("blocked: "):])
                    break
            if hit is None:
                return released
            f, upstream = hit
            meta = read_header(self.path("pending", f))
            meta["status"] = "exit=- verdict=FAILED:upstream {} failed".format(upstream)
            _write_json(self.path("failed", f[:-3] + ".meta"), meta)
            shutil.move(self.path("pending", f), self.path("failed", f))
            with open(self.path("logs", f[:-3] + ".log"), "a") as fh:
                fh.write("[qrun] not run: FAILED:upstream {} failed\n".format(upstream))
            self._changed(meta["lane"])
            released.append(f[:-3])

    def tick(self):
        self._reap()
        for lane in GPU_LANES:
            self._start_gpu(lane)
        self._start_cpu()
        self._stall()
        self._status()
        _write_json(self._state_path, self.state)

    @staticmethod
    def _job_env(name, meta):
        env = dict(os.environ, QRUN_LANE=meta["lane"], QRUN_JOB=name)
        env.setdefault("CLASPR_SSD", DEFAULT_SSD)                   # cron has no login env: jobs that read the data root would not find it
        if meta["lane"] in GPU_LANES:
            env["CUDA_VISIBLE_DEVICES"] = meta["lane"][3:]
        return env

    def _spawn(self, name, meta):
        job, log, exitfile = (self.path("running", name + ".sh"), self.path("logs", name + ".log"),
                              self.path("running", name + ".exit"))
        env = self._job_env(name, meta)
        p = subprocess.Popen(["sh", "-c", 'bash "$1" >> "$2" 2>&1; echo $? > "$3"', "sh", job, log, exitfile],
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env,
                             start_new_session=True)
        return p.pid

    def _start(self, fname):
        name, meta = fname[:-3], read_header(self.path("pending", fname))
        shutil.move(self.path("pending", fname), self.path("running", fname))
        meta.update(start=self.now(), pid=self._spawn(name, meta))
        try:
            _write_json(self.path("running", name + ".meta"), meta)
        except OSError as exc:        # no room for the meta file: the job cannot be tracked, so it does not run
            self._kill(meta["pid"])
            shutil.move(self.path("running", fname), self.path("pending", fname))
            print("qrun: {}: could not write its meta file, put back in pending ({!r})".format(name, exc), file=sys.stderr)
            return
        self._changed(meta["lane"])

    def _fail_unreadable(self, name):
        """A running job whose .meta is empty or corrupt (a full disk did it once): fail it and let the queue go on."""
        print("qrun: {}: its meta file is unreadable; the job is marked failed".format(name), file=sys.stderr)
        script = self.path("running", name + ".sh")
        lane = read_header(script)["lane"] if os.path.exists(script) else "cpu"
        for ext in (".sh", ".meta"):
            if os.path.exists(self.path("running", name + ext)):
                shutil.move(self.path("running", name + ext), self.path("failed", name + ext))
        if os.path.exists(self.path("running", name + ".exit")):
            os.remove(self.path("running", name + ".exit"))
        with open(self.path("logs", name + ".log"), "a") as fh:
            fh.write("[qrun] meta file unreadable: failed (the job's process, if still running, is not tracked)\n")
        self._changed(lane)

    def _reap(self):
        for f in sorted(os.listdir(self.path("running")), key=order):
            if f.endswith(".meta") and _read_json(self.path("running", f)) is None:
                self._fail_unreadable(f[:-5])
        for name, meta in self.running():
            exitfile = self.path("running", name + ".exit")
            code, tag = None, ""
            if os.path.exists(exitfile):
                code = int(open(exitfile).read().strip() or 255)
            elif self.now() - meta["start"] > meta["max_s"]:
                self._kill(meta["pid"])
                code = 124
            elif self._gpu_stalled(name, meta):
                self._kill(meta["pid"])
                code, tag = 124, "FAILED_STALLED_"
            elif not _alive(meta["pid"]):
                code = 255                       # gone without an exit code: the machine restarted or it was killed
            if code is None:
                continue
            with open(self.path("logs", name + ".log"), "a") as fh:
                fh.write("[qrun] exit {}{}\n".format(code, " (stalled: GPU idle)" if tag else " (past its max runtime)" if code == 124 else ""))
            why = verdict(self.path("running", name + ".sh"), self.path("logs", name + ".log"), self._job_env(name, meta)) if code == 0 else None
            meta["status"] = "exit={} verdict={}".format(code, "FAILED:" + why if why else "OK" if code == 0 else "FAILED")
            _write_json(self.path("running", name + ".meta"), meta)
            for ext in (".sh", ".meta"):
                shutil.move(self.path("running", name + ext), self.path("done" if code == 0 and not why else "failed", tag + name + ext))
            if os.path.exists(exitfile):
                os.remove(exitfile)
            if tag:
                shutil.copy(self.path("logs", name + ".log"), self.path("logs", tag + name + ".log"))
                self.state["gpu_stalled"] = "STALLED {} killed at {}: GPU idle".format(name, time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(self.now())))
            if why:
                with open(self.path("logs", name + ".log"), "a") as fh:
                    fh.write("[qrun] FAILED:{}\n".format(why))
            self._changed(meta["lane"])
            if meta["lane"] in GPU_LANES:
                self.state["own_done"][meta["lane"]] = self.now()

    def _gpu_stalled(self, name, meta):
        """True when this running job's GPU has been under GPU_IDLE_PCT for the whole idle window; the clock is in the state file."""
        window = float(os.environ.get("QRUN_GPU_IDLE_S", GPU_IDLE_S))
        clocks = self.state.setdefault("gpu_idle", {})
        util = self.gpus.util(meta["lane"]) if meta["lane"] in GPU_LANES and not meta.get("idle_ok") and window else None
        if util is None or util >= GPU_IDLE_PCT:
            clocks.pop(meta["lane"], None)
            return False
        clock = clocks.setdefault(meta["lane"], {"job": name, "since": self.now()})
        if clock["job"] != name:
            clock.update(job=name, since=self.now())
        return self.now() - clock["since"] >= window

    @staticmethod
    def _kill(pid):
        try:
            os.killpg(pid, signal.SIGTERM)
            deadline = time.time() + KILL_GRACE_S
            while _alive(pid) and time.time() < deadline:
                time.sleep(0.1)
                try:
                    os.waitpid(pid, os.WNOHANG)
                except ChildProcessError:
                    pass
            if _alive(pid):
                os.killpg(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    def _start_gpu(self, lane):
        util = self.gpus.util(lane)
        idle = self.state["idle"]
        if util is None or util >= BUSY_PCT:
            idle[lane] = None
        elif idle.get(lane) is None:
            idle[lane] = self.now()
        if any(m["lane"] == lane for _, m in self.running()):
            return
        queue = self.ready(lane)
        if queue and read_header(self.path("pending", queue[0]))["carla"]:   # its CARLA server keeps the GPU busy: no idle or foreign test
            self._start(queue[0])
            idle[lane] = None
            self.state["own_done"].pop(lane, None)
            return
        # A job of ours has just ended here and the GPU is quiet with no foreign process on it: the next job goes at once.
        # (Anything foreign on it since, or no way to tell, and the full idle wait applies again.)
        own = self.state["own_done"].get(lane) is not None
        if own and not (util is not None and util < BUSY_PCT and self.gpus.foreign(lane, set()) is False):
            self.state["own_done"].pop(lane, None)
            own = False
        if idle.get(lane) is None:
            return
        if not (self.force or own) and self.now() - idle[lane] < self.idle_s:   # --force: a lane known idle starts at once
            return
        if not queue:
            return
        if read_header(self.path("pending", queue[0]))["timed"]:
            if getattr(self.gpus, "jetson", False) and self.running():   # nothing of ours may share the Jetson with a timed job
                return
            sids = {m["pid"] for _, m in self.running() if m["lane"] == lane}
            if self.gpus.foreign(lane, sids) is not False:      # a foreign process, or no way to tell
                return
        self._start(queue[0])
        idle[lane] = None
        self.state["own_done"].pop(lane, None)

    def _start_cpu(self):
        run = [m for _, m in self.running() if m["lane"] == "cpu"]
        if any(m["timed"] for m in run):
            return
        for fname in self.ready("cpu"):
            if len(run) >= self.cpu_jobs:
                return
            if read_header(self.path("pending", fname))["timed"]:
                if run:
                    return                                      # a timed cpu job gets the cpu to itself
                self._start(fname)
                return
            self._start(fname)
            run.append({})

    def _stall(self):
        """Name a stall in ``self.stall`` (for status.txt) and start the next job of each GPU lane that has none running."""
        now = self.now()
        running = self.running()
        pending = {l for l in LANES if self.ready(l)}          # a waiting job is not work the lane could be doing
        logs = [self.path("logs", n + ".log") for n, _ in running]
        activity = stall_check.last_activity(now, list(self.state["changed"].values()) + [self.state.setdefault("watching_since", now)],
                                             logs, stall_check.roots())
        named, start = stall_check.stalled_lanes(now, activity, pending, {m["lane"] for _, m in running})
        if not named:
            self.state.pop("stall_since", None)
            self.stall = None
            return
        since = self.state.setdefault("stall_since", now)
        self.stall = stall_check.status_line(since, named)
        for lane in start:
            queue = self.ready(lane)
            if lane in GPU_LANES and not (read_header(self.path("pending", queue[0]))["timed"] and self.gpus.foreign(lane, set()) is not False):
                self._start(queue[0])

    def _status(self):
        stamp = lambda t: time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(t)) if t else "never"
        lines = []
        for lane in LANES:
            jobs = [n for n, m in self.running() if m["lane"] == lane]
            util = self.gpus.util(lane) if lane in GPU_LANES else None
            queued = len(self.ready(lane))
            waits = [(f, self.waiting_on(f)) for f in self.pending(lane)]
            waits = [w for w in waits if w[1]]
            warn = " WARN=util-unreadable" if lane in GPU_LANES and util is None and queued and not jobs else ""
            lines.append("{} job={} util={} queue={} changed={}{}".format(
                lane, ",".join(jobs) or "-", "-" if util is None else "{}%".format(util), queued,
                stamp(self.state["changed"].get(lane)), warn)
                         + (" waiting={}".format(len(waits)) if waits else "")
                         + ("".join(" {}={}".format(f[:-3], ",".join(w)) for f, w in waits if any(x.startswith("blocked") for x in w))))
        if self.stall:
            lines.append(self.stall)
        if "gpu_stalled" in self.state:
            lines.append(self.state["gpu_stalled"])
        with open(self.path("status.txt"), "w") as fh:
            fh.write("\n".join(lines) + "\n")


def _write_json(path, obj):
    """Write ``obj`` as JSON through a temporary file, so a full disk never leaves an empty or half-written ``path``."""
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _read_json(path):
    """The JSON in ``path``, or None when it is missing, empty or corrupt."""
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def order(fname):
    """Queue order of a job file: its numeric NN prefix (9 before 10 before 100), then the name; unnumbered files last."""
    m = re.match(r"(\d+)_", fname)
    return (int(m.group(1)) if m else float("inf"), fname)


def _alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


# ---------------------------------------------------------------- commands
def cron_line(script):
    env = "QRUN_HOME={} ".format(HOME) if "QRUN_HOME" in os.environ else ""   # cron has no environment of its own
    return "*/5 * * * * {}{} {} tick >> {}/logs/tick.log 2>&1  # qrun".format(env, sys.executable, script, HOME)


def install_cron(script, show_only=False):
    line = cron_line(script)
    if show_only:
        return line
    old = _run(["crontab", "-l"]) or ""
    kept = "".join(l for l in old.splitlines(True) if "# qrun" not in l)
    subprocess.run(["crontab", "-"], input=kept + line + "\n", text=True, check=True)
    return line


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    add = sub.add_parser("add")
    add.add_argument("script", help="a shell script file, or - for stdin")
    add.add_argument("--lane", choices=LANES, default=None, help="default: the script's header, else gpu0")
    add.add_argument("--timed", choices=("yes", "no"), default=None, help="default: the script's header, else no")
    add.add_argument("--max-runtime", default=None, help="default: the script's header, else 4h")
    add.add_argument("--name", default=None)
    add.add_argument("--after", action="append", default=[], metavar="JOB", help="stay pending until the job of this name is in done/ (repeatable)")
    add.add_argument("--after-any", action="append", default=[], metavar="JOB", help="stay pending until the job of this name has ended, done or failed (ordering only; repeatable)")
    add.add_argument("--when-exists", action="append", default=[], metavar="PATH", help="stay pending until this path exists (repeatable)")
    for name in ("ls", "status"):
        sub.add_parser(name)
    sub.add_parser("tick").add_argument("--force", action="store_true", help="start on a lane that is idle now, without the 15 minute wait")
    sub.add_parser("release")
    cron = sub.add_parser("install-cron")
    cron.add_argument("--print", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "tick":
        os.makedirs(HOME, exist_ok=True)
        with open(os.path.join(HOME, ".lock"), "w") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return 0                     # the previous tick is still running
            Queue(force=a.force).tick()
        return 0
    if a.cmd == "release":
        q = Queue()
        for name in q.release_blocked():
            print("released (marked failed): " + name)
        _write_json(q._state_path, q.state)
        return 0
    if a.cmd == "install-cron":
        print(install_cron(os.path.abspath(__file__), a.print))
        return 0
    q = Queue()
    if a.cmd == "add":
        text = sys.stdin.read() if a.script == "-" else open(a.script).read()
        print(q.add(text, a.lane, None if a.timed is None else a.timed == "yes", a.max_runtime, a.name or os.path.splitext(os.path.basename(a.script))[0] or "job",
                    a.after, a.when_exists, a.after_any))
    elif a.cmd == "ls":
        for d in ("running", "pending", "failed", "done"):
            print("{}: {}".format(d, " ".join(f for f in sorted(os.listdir(q.path(d))) if f.endswith(".sh")) or "-"))
    else:
        print(open(q.path("status.txt")).read() if os.path.exists(q.path("status.txt")) else "no status yet: run `qrun tick`", end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
