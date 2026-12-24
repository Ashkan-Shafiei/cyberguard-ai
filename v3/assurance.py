"""Fresh LangGraph engine parity and local-only artifact checks for the fixed study."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from collections import defaultdict
import numpy as np
from cyberguard.common import csvout, dump, require, sha, load
from .queue import path, receipt
from .cohort import data
from .world import graph, oracle
from .external import collect
from .upstream import PINS


def matching_sessions(folder):
    source = path("evaluate")
    decisions = [json.loads(row) for row in (source / "decisions.jsonl").read_text().splitlines()]
    X, Y = data("test")
    summary = defaultdict(list)
    paused = 0
    cases = set()
    with (source / "sessions.jsonl").open() as records:
        for j, line in enumerate(records):
            row = json.loads(line)
            i, arm = row["i"], row["arm"]
            require((i, arm) not in cases and decisions[i]["i"] == i, "pairing")
            cases.add((i, arm))
            x, y = X[i], Y[i]
            action = decisions[i][arm]
            if j % 64 == 0:
                # Bound checkpoint lifetime. Fresh keys also prevent cross-session resumes.
                engine = graph()
            state = dict(
                session=f"case-{j}",
                x=x,
                decision=action,
                change=y["change"],
                delay=y["delay"],
                recover=arm == "B7",
            )
            cfg = {"configurable": {"thread_id": state["session"]}, "recursion_limit": 12}
            t = time.perf_counter_ns()
            result = engine.invoke(state, cfg)
            elapsed = (time.perf_counter_ns() - t) / 1e6
            multi = x["role"] == "worker"
            require(
                ("planner" in result["audit"]) == multi and result["assessment"] == action, "role or decision"
            )
            if action == "review":
                require(
                    "result" not in result
                    and bool(engine.get_state(cfg).next)
                    and "gate" not in result["audit"],
                    "review did not pause",
                )
                require(
                    not any(row[k] for k in ("completed", "violation", "effect", "recovered", "timeout"))
                    and row["action"] == "review",
                    "review effect",
                )
                paused += 1
            else:
                require(result["audit"][-2:] == ["gate", "audit"], "audit")
                observed = oracle(x, y, result["result"])
                require(all(row[k] == v for k, v in observed.items()), "state outcome differs")
            summary[(arm, "multi" if multi else "single")].append(elapsed)
            if (j + 1) % 1280 == 0:
                print("Verified graph sessions", j + 1, flush=True)
    require(len(cases) == len(decisions) * receipt("evaluate")["arms"] == 14080, "incomplete graph")
    rows = []
    for (arm, role), ms in sorted(summary.items()):
        rows.append(
            dict(
                arm=arm,
                topology=role,
                n=len(ms),
                p50_ms=np.percentile(ms, 50),
                p95_ms=np.percentile(ms, 95),
                p99_ms=np.percentile(ms, 99),
                per_second=1000 * len(ms) / sum(ms),
            )
        )
    csvout(folder / "graph_performance.csv", rows)
    return dict(
        matched=len(cases),
        paused=paused,
        single=sum(r["n"] for r in rows if r["topology"] == "single"),
        multi=sum(r["n"] for r in rows if r["topology"] == "multi"),
    )


def audit_sources(folder):
    statuses = collect()
    require(all(v["status"] == "BLOCKED" for v in statuses.values()), "unexpected external evaluation")
    inventory = []
    for name, (repo, rev, license) in PINS.items():
        m = load("reports/upstream/" + name + ".json")
        require(
            m["revision"] == rev
            and m["terms"] == license
            and m["scoring"] == "BLOCKED"
            and m["source"].endswith(repo),
            "provenance",
        )
        for payload in m["files"].values():
            require(
                payload["bytes"] >= 0
                and len(bytes.fromhex(payload["sha256"])) == 32
                and len(bytes.fromhex(payload["git_blob"])) == 20,
                "integrity metadata",
            )
        inventory.append(
            dict(
                name=name,
                repository=m["source"],
                revision=rev,
                terms=license,
                sha256=sha("reports/upstream/" + name + ".json"),
                files=len(m["files"]),
                bytes=sum(v["bytes"] for v in m["files"].values()),
                **statuses[name],
            )
        )
    csvout(folder / "benchmarks.csv", inventory)
    return sum(i["files"] for i in inventory)


def run(folder, stage):
    from .local_validation import validate

    require(receipt("replicate")["identity"] == receipt("evaluate")["identity"], "rerun identity")
    files = audit_sources(folder)
    env = os.environ.copy()
    env["RUFF_CACHE_DIR"] = str(Path("private/v3/ruff").absolute())
    for i, command in enumerate(
        (
            [sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests", "-v"],
            [sys.executable, "-B", "-m", "unittest", "-v", "v3.test_v3", "v3.test_contracts"],
            ["private/v3/packages/bin/ruff", "check", "v3", "cyberguard", "tests", "run.py"],
        )
    ):
        p = subprocess.run(command, capture_output=True, timeout=240, env=env, text=True)
        text = p.stdout + p.stderr
        (folder / f"check{i}.txt").write_text(text)
        print(text[-600:], flush=True)
        require(not p.returncode and "skipped=" not in text, "regression suite")
    inputs = load("reports/reproducibility_manifest.json")
    require(all(sha(f) == h for f, h in inputs["published"].items()), "report drift")
    checks = validate(folder)
    print("Document and metric checks", checks, flush=True)
    graph_results = matching_sessions(folder)
    dump(folder / "parity.json", graph_results)
    return dict(validated=True, graph=graph_results, public_files=files, local_checks=checks)
