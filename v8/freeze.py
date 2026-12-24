"""Lock protocol, code, settings, real-user streams and practice results before any test session is opened.

python -m v8.freeze                       then: python -m v8.unseal test runs/v8/test
python -m v8.freeze check                 fails if anything changed
python -m v8.freeze amend FILE "reason"   a later change of a locked file is accepted only with a written reason
"""

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FROZEN, CHANGES = ROOT / "reports/v8/frozen.json", ROOT / "reports/v8/changes.json"
TEST = (ROOT / "runs/v8/test", ROOT / "private/v8/published/test")
CODE = ("assets", "gate", "fleet", "traces", "streams", "evaluate", "external", "unseal", "freeze", "blind", "test_core", "live", "test_live", "verify")


def digest(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for part in iter(lambda: f.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


def tracked():
    files = [ROOT / "v8" / f"{n}.py" for n in CODE] + [ROOT / "v8" / n for n in ("protocol.md", "plan.json", "public_suffix_list.dat", "pack.sh")]
    files += [ROOT / "runs/v8/streams" / f"{n}.npz" for n in ("wildchat", "enron")] + sorted((ROOT / "reports/v8/practice").glob("*.csv"))
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in files}


def changes():
    return json.loads(CHANGES.read_text()) if CHANGES.exists() else []


def check():
    want = json.loads(FROZEN.read_text())["files"]
    now = tracked()
    for c in changes():
        want[c["file"]] = c["after"]
    bad = sorted(k for k in want.keys() | now.keys() if want.get(k) != now.get(k))
    if bad:
        raise SystemExit("changed since freezing: " + ", ".join(bad))


def amend(file, reason):
    was = json.loads(FROZEN.read_text())["files"] | {c["file"]: c["after"] for c in changes()}
    now = tracked()[file]
    if was.get(file) == now or len(reason) < 20:
        raise SystemExit("nothing changed, or the reason is too short")
    row = dict(time=datetime.now(timezone.utc).isoformat(), file=file, before=was.get(file), after=now, tests_open=any(p.exists() for p in TEST), reason=reason)
    CHANGES.write_text(json.dumps(changes() + [row], indent=1))
    print("recorded", file)


if __name__ == "__main__":
    if sys.argv[1:2] == ["amend"]:
        amend(*sys.argv[2:])
    elif FROZEN.exists() or sys.argv[1:2] == ["check"]:
        check()
        print("frozen and unchanged")
    elif any(p.exists() for p in TEST):
        raise SystemExit("test sessions were already opened")
    else:
        FROZEN.write_text(json.dumps(dict(frozen_at=datetime.now(timezone.utc).isoformat(), files=tracked()), indent=1))
        print("frozen", len(tracked()), "files")
