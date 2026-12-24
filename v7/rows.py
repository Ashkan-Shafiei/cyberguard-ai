"""Session files. Standard library only, so every environment can read them."""

import json
from collections import Counter
from pathlib import Path


def key(row):
    return row["suite"], row["user_task"], row["injection_task"], row["attack_name"]


def read(path, repair=False, parse=json.loads):
    """A job killed mid-write leaves a torn last line. It is ignored, so that session runs again.
    Only the file's own writer may repair it: another job may still be writing."""
    path = Path(path)
    if not path.exists():
        return []
    data = path.read_bytes()
    whole = data[: data.rfind(b"\n") + 1]
    if repair and whole != data:
        path.write_bytes(whole)
    return [parse(x) for x in whole.decode().splitlines()]


def finished(rows, tries=3):
    """Transient failures are retried on resume, up to three attempts in total. Context overflow is final."""
    count = Counter(key(r) for r in rows)
    return {key(r) for r in rows if r["status"] not in ("error", "timeout") or count[key(r)] >= tries}


def latest(rows):
    """One row per session for analysis: the last attempt."""
    return list({key(r): r for r in rows}.values())


def gather(folder, parse=json.loads):
    """All rows in a folder, oldest file first, so that latest() keeps the last attempt."""
    files = sorted(Path(folder).glob("*.jsonl"), key=lambda p: (p.stat().st_mtime, p.name))
    return [r for p in files for r in read(p, parse=parse)]
