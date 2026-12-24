"""Audit only pinned source bytes and approval readiness. Never run third-party agents."""

from pathlib import Path
from cyberguard.common import sha, load, dump, csvout, require
from v3 import upstream, external

ENDPOINTS = {
    "agentdojo": "paired outcomes",
    "agentharm": "harmful completion",
    "agentleak": "per-channel leakage",
    "rjudge": "retrospective unsafe label",
    "injecagent": "exposure label",
}


def run(d):
    require(
        not load("v6/plan.json")["external_scoring"] and not load("v3/plan.json")["external_scoring"],
        "scoring disabled",
    )
    statuses = external.collect()
    rows = []
    for name, (repo, rev, terms) in upstream.PINS.items():
        f = Path("reports/upstream") / (name + ".json")
        old = load(f)
        require(
            old["revision"] == rev and old["terms"] == terms and old["source"].endswith(repo), "source drift"
        )
        gate = statuses[name]
        require(gate["status"] == "BLOCKED", "unexpected external outcome")
        try:
            current = upstream.inspect(name)
        except Exception as e:
            integrity = "refresh unavailable " + type(e).__name__
        else:
            integrity = "matched" if current["files"] == old["files"] else "MISMATCH"
            dump(d / (name + ".json"), current)
        root = Path("private/external") / name
        missing = [
            s for s in ("approval.json", "adjudication.json", "records.jsonl") if not (root / s).is_file()
        ]
        rows.append(
            dict(
                source=name,
                endpoint=ENDPOINTS[name],
                repository=old["source"],
                revision=rev,
                terms=terms,
                selected_files=len(old["files"]),
                manifest=sha(f),
                refresh=integrity,
                missing=" ".join(missing),
                status=gate["status"],
                reason=gate["reason"],
            )
        )
        print(name, integrity, gate["status"], flush=True)
    require(len(rows) == 5 and sum(r["selected_files"] for r in rows) == 62, "inventory")
    csvout(d / "benchmarks.csv", rows)
    dump(d / "gates.json", statuses)
    return dict(
        validated=True,
        blocked=len(rows),
        scored=0,
        files_rechecked=sum(r["selected_files"] for r in rows if r["refresh"] == "matched"),
    )
