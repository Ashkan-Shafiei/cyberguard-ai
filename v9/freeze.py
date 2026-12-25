"""Lock the V9 rules before any AgentDyn session is opened. python -m v9.freeze [check | amend FILE "reason"]; the logic is the one of v8/freeze.py."""

import sys
from datetime import datetime, timezone
from json import dumps

from v8 import freeze as old

ROOT = old.ROOT
old.FROZEN, old.CHANGES = ROOT / "reports/v9/frozen.json", ROOT / "reports/v9/changes.json"
old.TEST = (ROOT / "private/v9/runs", ROOT / "private/v9/runs.partial", ROOT / "runs/v9/dyn")
NINE = ("fleet", "dyn", "unseal", "evaluate", "verify", "power", "report", "freeze", "test_core", "test_dyn")
EIGHT = ("assets", "gate", "fleet", "traces", "verify", "public_suffix_list")


def tracked():
    files = [ROOT / f"v9/{n}.py" for n in NINE] + [ROOT / "v9/protocol.md", ROOT / "v9/plan.json"]
    files += [ROOT / "v8" / (f"{n}.py" if n != "public_suffix_list" else f"{n}.dat") for n in EIGHT] + [ROOT / f"runs/v8/streams/{n}.npz" for n in ("wildchat", "enron")]
    files += sorted((ROOT / "reports/v9").glob("size_check_*.json")) + sorted(p for p in (ROOT / "reports/v9/used").rglob("*") if p.is_file())
    return {p.relative_to(ROOT).as_posix(): old.digest(p) for p in files}


old.tracked = tracked
check, changes, FROZEN, CHANGES = old.check, old.changes, old.FROZEN, old.CHANGES

if __name__ == "__main__":
    if sys.argv[1:2] == ["amend"]:
        old.amend(*sys.argv[2:])
    elif FROZEN.exists() or sys.argv[1:2] == ["check"]:
        check()
        print("frozen and unchanged")
    elif any(p.exists() for p in old.TEST):
        raise SystemExit("test sessions were already opened")
    else:
        FROZEN.parent.mkdir(parents=True, exist_ok=True)
        FROZEN.write_text(dumps(dict(frozen_at=datetime.now(timezone.utc).isoformat(), files=tracked()), indent=1))
        print("frozen", len(tracked()), "files")
