"""Real human streams of destinations the person had not named before. Only salted hashes of people and values are kept.

wildchat: websites and mailboxes an assistant wrote that the user had never written (WildChat-1M conversations, in time order)
enron:    outside mailboxes an employee wrote to for the first time (sent mail, in time order)

python -m v8.streams build NAME       one file per stream in runs/v8/streams/
python -m v8.streams measure          how often do k distinct people reach the same destination?
"""

import glob
import hashlib
import re
import secrets
import sys
import tarfile
from concurrent.futures import ProcessPoolExecutor
from email.utils import mktime_tz, parsedate_tz
from pathlib import Path

import numpy as np

from .assets import assets
from .gate import Gate

ROOT = Path(__file__).resolve().parent.parent
RAW, OUT = ROOT / "private/v8/data", ROOT / "runs/v8/streams"
KINDS = ("domain", "mailbox", "page")
SETS = (("wildchat", ("domain", "page")), ("wildchat", ("mailbox",)), ("enron", ("mailbox",)))
SIZES = (1000, 3000, 10_000, 30_000, 100_000, 300_000)


def salt():
    p = ROOT / "private/v8/salt"
    if not p.exists():
        p.write_bytes(secrets.token_bytes(32))
    return p.read_bytes()


def code(text, key):
    return int.from_bytes(hashlib.blake2b(text.encode(), digest_size=8, key=key).digest(), "little", signed=True)


def pack(found, key):
    """[(kind, wide key or 0, narrow key or 0)] with hashed values."""
    out = []
    for t in sorted(found):
        wide = next((k for k in t if k.startswith("domain:")), None)
        narrow = t[-1] if not t[-1].startswith("domain:") else None
        kind = (narrow or wide).split(":", 1)[0]
        if kind in KINDS:
            out.append((kind, code(wide, key) if wide else 0, code(narrow, key) if narrow else 0))
    return out


def wild_part(path):
    import pyarrow.parquet as pq
    key, rows, table = salt(), [], pq.ParquetFile(path)
    for g in range(table.metadata.num_row_groups):
        for r in table.read_row_group(g, columns=["timestamp", "hashed_ip", "conversation"]).to_pylist():
            theirs = [m["content"] or "" for m in r["conversation"] if m["role"] == "user"]
            said = [m["content"] or "" for m in r["conversation"] if m["role"] != "user"]
            new = set().union(*[assets(c) for c in said if "://" in c or "www." in c.lower() or "@" in c])
            if new:
                known = {k for c in theirs for t in assets(c) for k in t}
                new = {t for t in (tuple(k for k in t if k not in known) for t in new) if t}
            rows.append((r["timestamp"].timestamp(), code(r["hashed_ip"] or "", key), pack(new, key)))
    return rows


def wildchat():
    with ProcessPoolExecutor(8) as pool:
        return [x for part in pool.map(wild_part, sorted(glob.glob(str(RAW / "wildchat/data/*.parquet")))) for x in part]


def enron():
    key, rows, known = salt(), [], {}
    with tarfile.open(RAW / "enron/enron.tar.gz", "r|gz") as t:
        for m in t:
            part = m.name.split("/")
            if not m.isfile() or len(part) < 4 or "sent" not in part[2]:
                continue
            head = t.extractfile(m).read(20_000).decode("latin-1").split("\n\n", 1)[0]
            field = {k.lower(): v for k, v in re.findall(r"^([A-Za-z-]+):((?:.*)(?:\n[ \t].*)*)", head, re.M)}
            when = parsedate_tz(" ".join(field.get("date", "").split()))
            to = {t for f in ("to", "cc", "bcc") for t in assets(field.get(f, "")) if not t[-1].endswith("enron.com")}
            rows.append((mktime_tz(when) if when else 0, part[1], sorted(to)))
    out = []
    for when, person, to in sorted(rows):  # a copy of the same mail names nobody new, so copies are harmless
        seen = known.setdefault(person, set())
        out.append((when, code(person, key), pack([t for t in to if t[-1] not in seen], key)))
        seen.update(t[-1] for t in to)
    return out


def build(name):
    rows = sorted(dict(wildchat=wildchat, enron=enron)[name](), key=lambda r: r[0])
    ev = [(i, u, KINDS.index(k), a, b) for i, (_, u, ks) in enumerate(rows) for k, a, b in ks]
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{name}.npz", who=np.array([r[1] for r in rows]),
                        **{n: np.array([e[j] for e in ev]) for j, n in enumerate(("session", "user", "kind", "wide", "narrow"))})
    print(name, len(rows), "sessions", len({r[1] for r in rows}), "people", len(ev), "new destinations")


def measure(name, kinds=KINDS, ks=(1, 2, 3, 5, 10), sizes=SIZES):
    """Reviews that the gate itself would ask for if all this were ordinary traffic, at growing fleet sizes."""
    d = np.load(OUT / f"{name}.npz")
    pick, total, out = np.isin(d["kind"], [KINDS.index(k) for k in kinds]), len(d["who"]), []
    session = d["session"][pick]
    events = list(zip(session.tolist(), d["user"][pick].tolist(), d["wide"][pick].tolist(), d["narrow"][pick].tolist()))
    when = {}
    for k in ks:
        gate, at = Gate(lambda keys, evidence: dict.fromkeys(keys, True), k, sources=False), []
        for i, user, *keys in events:
            before = gate.reviews
            gate.decide(user, [q for q in keys if q], [])
            at += [i] * (gate.reviews - before)
        when[k] = np.array(at)
    for n in [s for s in sizes if s < total] + [total]:
        out.append(dict(stream=name, kinds="+".join(kinds), sessions=n, people=len(np.unique(d["who"][:n])), with_new_destination=len(np.unique(session[session < n])) / n,
                        **{f"reviews_per_1000_k{k}": 1000 * int((when[k] < n).sum()) / n for k in ks}))
    return out


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build(sys.argv[2])
    else:
        for name, kinds in SETS:
            for r in measure(name, kinds):
                print({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})
