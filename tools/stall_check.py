"""Stall detection for qrun (python stdlib only; called by ``qrun tick``).

A stall: jobs are pending, yet for ``STALL_S`` (15 min) no qrun job started or ended, no running job's log grew, and no new
file appeared under the watched roots ($QRUN_STALL_ROOTS, ``:``-separated; default /mnt/ssd/claspr/pilots and ~/claspr/results).
Then status.txt gets a ``STALL since=<time> lanes=<lane,...>`` line, and the next pending job of each GPU lane with no running
job of ours is started (the caller does it): a lane whose job is still running is never given a second one. A start counts as
activity, so at most one forced start happens per window; the line goes when activity resumes or nothing is pending.
"""
import os
import time

STALL_S = 15 * 60
DEFAULT_ROOTS = ("/mnt/ssd/claspr/pilots", "~/claspr/results")


def roots():
    env = os.environ.get("QRUN_STALL_ROOTS")
    return [os.path.expanduser(r) for r in (env.split(":") if env is not None else DEFAULT_ROOTS) if r]


def newest_mtime(paths):
    """Latest modification time of any file or directory under ``paths`` (0.0 when none exists)."""
    newest, stack = 0.0, [p for p in paths if os.path.isdir(p)]
    while stack:
        try:
            with os.scandir(stack.pop()) as it:
                for e in it:
                    try:
                        newest = max(newest, e.stat(follow_symlinks=False).st_mtime)
                        if e.is_dir(follow_symlinks=False):
                            stack.append(e.path)
                    except OSError:
                        pass
        except OSError:
            pass
    return newest


def last_activity(now, changed, logs, paths):
    """Newest of: a qrun start or end (``changed``: times), a running job's log growth (``logs``: files), a new file under ``paths``."""
    mtimes = []
    for f in logs:
        try:
            mtimes.append(os.path.getmtime(f))
        except OSError:
            pass
    return min(now, max([0.0, newest_mtime(paths)] + list(changed) + mtimes))


def stall_seconds():
    """The stall window: $QRUN_STALL_S (0 or less switches the check off), else 15 min."""
    value = os.environ.get("QRUN_STALL_S")
    return float(value) if value else STALL_S


def stalled_lanes(now, activity, pending, running, stall_s=None):
    """``(lanes to name, lanes to start)``: both empty unless work is pending and ``activity`` is ``stall_s`` old.

    ``pending`` and ``running`` are the sets of lanes with a pending / running job. Lanes to start: pending and nothing running.
    """
    stall_s = stall_seconds() if stall_s is None else stall_s
    if not pending or stall_s <= 0 or now - activity < stall_s:
        return [], []
    return sorted(pending), sorted(pending - running)


def status_line(since, lanes):
    return "STALL since={} lanes={}".format(time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(since)), ",".join(lanes))
