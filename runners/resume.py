"""Append-as-you-go result files for long runners: every finished unit is written (one write, flushed to disk), a kill keeps what finished, and ``--resume`` skips it."""
import json
import os


def load_rows(path):
    """The rows of a jsonl file. A last line cut off by a kill is dropped from the file (everything before it is kept) so the next append starts clean."""
    rows, good = [], 0
    if not os.path.exists(path):
        return rows
    with open(path, "rb") as f:
        data = f.read()
    for line in data.splitlines(keepends=True):
        try:
            rows.append(json.loads(line))
        except ValueError:
            break
        good += len(line)
    if good < len(data):
        with open(path, "r+b") as f:
            f.truncate(good)
    return rows


class Appender:
    """``append(rows)`` writes the rows of one finished unit in a single write and flushes them to disk."""

    def __init__(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.f = open(path, "a")

    def __call__(self, rows):
        self.f.write("".join(json.dumps(r, default=str) + "\n" for r in rows))
        self.f.flush()
        os.fsync(self.f.fileno())

    def close(self):
        self.f.close()


def refuse_overwrite(path, resume):
    """A message when ``path`` already holds results and ``--resume`` was not given (results are never overwritten), else None."""
    if os.path.exists(path) and os.path.getsize(path) and not resume:
        return "%s already has results: pass --resume to continue that run, or move the file away (nothing is overwritten)" % path
    return None
