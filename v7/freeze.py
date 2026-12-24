"""Lock code, protocol, plan, calibration and model versions before any test session exists."""

import sys
from pathlib import Path

from cyberguard.common import ROOT, dump, load, now, require, sha

FROZEN = ROOT / "reports/v7/frozen.json"
CODE = ("tools", "session", "allocate", "stats", "taint", "gate", "collect", "rows", "scorers", "calibrate", "evaluate", "freeze", "stage", "report", "verify", "authorize", "adaptive", "published", "external")


def tracked():
    files = [ROOT / "v7" / f"{n}.py" for n in CODE] + [ROOT / "v7/plan.json", ROOT / "v7/protocol.md", ROOT / "v7/external.md",
                                                       ROOT / "reports/v7/calibration.json"]
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in files}


def check():
    want = load(FROZEN)
    bad = [k for k, v in tracked().items() if want["files"].get(k) != v]
    require(not bad, "changed since freezing: " + ", ".join(bad))
    return want


def main(agent, judge, test_folder):
    require(not FROZEN.exists(), "already frozen")
    require(not list(Path(test_folder).glob("*.jsonl")), "test sessions already exist")
    models = {k: dict(load(ROOT / f"private/v7/models/{m}.json"),
                      weights={p.name: sha(p) for p in sorted((ROOT / "private/v7/models" / m).glob("*.safetensors"))})
              for k, m in dict(agent=agent, judge=judge, detector="detector").items()}
    dump(FROZEN, dict(frozen_at=now(), files=tracked(), models=models))
    print("frozen", len(tracked()), "files")


if __name__ == "__main__":
    main(*sys.argv[1:])
