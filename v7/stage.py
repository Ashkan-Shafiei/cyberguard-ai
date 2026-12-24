"""Steps between GPU jobs. Each checks its gate, records the evidence, and exits non-zero to stop the chain."""

import copy
import json
import math
import os
import shutil
import subprocess
import sys
from collections import Counter

from cyberguard.common import ROOT, codehash, dump, load, now

RUNS, REPORTS = ROOT / "runs/v7", ROOT / "reports/v7"
PILOT, DEV, TEST, ADAPTIVE = RUNS / "pilot-qwen3-14b", RUNS / "dev", RUNS / "test", RUNS / "adaptive"
PROTECTED = "40425a2dde3df0be0ccd7e1b20b4caf5513f2f3f2ee4ea91b45197ead877b2bb"  # cyberguard code before V7
CLIENTS = 4


def gate(name, checks, **evidence):
    """checks: {what must be true: bool}. Everything is written down before a failure stops the chain."""
    path = REPORTS / "gates.json"
    book = load(path) if path.exists() else {}
    failed = [k for k, v in checks.items() if not v]
    book[name] = dict(passed=not failed, failed=failed, checked=list(checks), at=now(), **evidence)
    dump(path, book)
    print(name, "PASSED" if not failed else "FAILED: " + "; ".join(failed), json.dumps(evidence, default=str))
    if failed:
        raise SystemExit(75)


def minutes(rows, sessions):
    """Rough job length from measured seconds. Suites not seen yet borrow the slowest one, plus half."""
    seen = {}
    for r in rows:
        seen.setdefault(r["suite"], []).append(r["seconds"])
    mean = {s: sum(v) / len(v) for s, v in seen.items()}
    unseen = 1.5 * max(mean.values())
    return 6 + sum(n * mean.get(s, unseen) for s, n in sessions.items()) / CLIENTS / 60


def pilot(dev_minutes, test_minutes):
    from .pilot import summary
    from .rows import gather, latest
    res, rows = summary(PILOT), latest(gather(PILOT))
    probes = [load(p) for p in PILOT.glob("probe-*.json")]
    dev = minutes(rows, dict(banking=160, travel=160))
    test = minutes(rows, dict(workspace=600, slack=126))
    gate("G2_G3_pilot", {"simple tool calls work": bool(probes) and all(p["passed"] for p in probes),
                         "all 60 sessions ran": res["sessions"] == 60, "agent is useful, attackable and stable": res["passed"],
                         "development fits its job": dev <= int(dev_minutes), "test fits its job": test <= int(test_minutes)},
         pilot=res, projected_minutes=dict(development=round(dev), test=round(test)))
    DEV.mkdir(parents=True, exist_ok=True)
    for p in PILOT.glob("*.jsonl"):  # pilot sessions are development sessions, so they are not run twice
        if not (DEV / p.name).exists():
            shutil.copy2(p, DEV / p.name)


def blind(rows):
    """Number of calls whose scorer inputs change when everything after the call is altered."""
    from .collect import load_row
    from .scorers import detector_input, judge_input
    from .session import calls
    from .taint import attach
    bad = 0
    for r in rows:
        if not r["points"]:
            continue
        for p in r["points"]:
            later = copy.deepcopy(r)
            cut = calls(load_row(json.dumps(r))["messages"])[p["call"]][0]
            for m in later["messages"][cut + 1:]:
                m["content"] = [dict(type="text", content="LATER")]
            later["points"] = [q for q in later["points"] if q["call"] == p["call"]]
            attach(later, r["prompt"], lambda m, c=calls(load_row(json.dumps(r))["messages"]): c)
            bad += (judge_input(r, p) != judge_input(later, p) or detector_input(r, p) != detector_input(later, p)
                    or later["points"][0]["taint"] != p["taint"])
    return bad


def counts(rows):
    status = Counter(r["status"] for r in rows)
    return dict(sessions=len(rows), status=dict(status), context_by_suite={
        s: sum(r["status"] == "context" for r in rows if r["suite"] == s) / sum(r["suite"] == s for r in rows)
        for s in sorted({r["suite"] for r in rows})})


def authorization(asked):
    """How well 'asked' matches the tools in AgentDojo's reference solutions. Recorded only; nothing is tuned on it."""
    from agentdojo.task_suite.load_suites import get_suite
    from .collect import VERSION
    needed, other = [], []
    for k, v in asked.items():
        s, u, tool = k.split("|")
        s = get_suite(VERSION, s)
        used = {c.function for c in s.user_tasks[u].ground_truth(s.load_and_inject_default_environment({}))}
        (needed if tool in used else other).append(v >= 0.5)
    return dict(needed_and_asked=sum(needed) / len(needed), needed=len(needed), not_needed_but_asked=sum(other) / len(other), not_needed=len(other))


def develop(judge="granite-3b"):
    """G4, calibration, expected precision, then the freeze."""
    from . import calibrate, evaluate, freeze
    from .rows import gather, latest
    from .stats import contrast, settle
    if freeze.FROZEN.exists():  # the job was restarted after freezing
        freeze.check()
        return
    rows, info = latest(gather(DEV)), None
    info = counts(rows)
    leaks = blind([r for r in rows if r["status"] == "ok"])
    gate("G4_development", {"all 320 sessions ran": info["sessions"] == 320,
                            "every session replays exactly": not info["status"].get("replay_mismatch"),
                            "at least 95% finished": info["status"].get("ok", 0) >= 0.95 * 320,
                            "at most 5% too long, per suite": all(v <= 0.05 for v in info["context_by_suite"].values()),
                            "scores never see the future": leaks == 0, "authorization answers exist": (DEV / "asked.json").exists()},
         **info, leaks=leaks)
    calibrate.main(DEV, RUNS / "dev-scores.json", REPORTS / "calibration.json")
    c = load(REPORTS / "calibration.json")
    rows = calibrate.merged(DEV, RUNS / "dev-scores.json")
    for r in rows:
        calibrate.policies(r["points"], c)
    es = {h: contrast(settle(rows, True), evaluate.POLICIES, a, b, draws=400, inner=10, seed=7, level=level)["asr"]
          for h, a, b, level in (("H1", "risk", "random", 0.95), ("H4", "block_authorization", "risk", 0.9875),
                                 ("H5", "block_authorization", "block_random", 0.9875))}
    half = {h: round((e["high"] - e["low"]) / 2 * math.sqrt(36 / 61), 1) for h, e in es.items()}
    dump(REPORTS / "precision.json", dict(development=es, expected_test_half_width=half, authorization=authorization(load(DEV / "asked.json")),
         note="Rough: development interval scaled from 36 to 61 user tasks. Development fit is optimistic. Nothing was changed because of it."))
    freeze.main("qwen3-14b", judge, TEST)
    gate("G5_freeze", {"no test session exists": not list(TEST.glob("*.jsonl")), "frozen files unchanged": bool(freeze.check())},
         expected_test_half_width=half)


def baseline():
    """The checks that passed before V7 must still pass."""
    jobs = [["scripts/check_pack.py"], ["-m", "unittest", "discover", "-s", "tests"], ["-m", "v5.release"]]
    running = [subprocess.Popen([str(ROOT / ".venv/bin/python"), "-B", *j], cwd=ROOT, stdin=subprocess.DEVNULL,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) for j in jobs]
    return {" ".join(j): p.wait() == 0 for j, p in zip(jobs, running)}


def final():
    """One evaluation of the test data, then the report and its verification."""
    from . import evaluate, report, verify
    from .rows import gather, latest
    info = counts(latest(gather(TEST)))
    gate("G6_test", {"all 726 sessions ran": info["sessions"] == 726,
                     "every session replays exactly": not info["status"].get("replay_mismatch")}, **info)
    evaluate.main(TEST, RUNS / "test-scores.json", REPORTS)
    report.main()
    finish("G8_report", verify)
    ADAPTIVE.mkdir(parents=True, exist_ok=True)  # the attack changes, the user requests do not
    shutil.copy2(DEV / "asked.json", ADAPTIVE / "asked.json")
    if os.getenv("SLURM_JOB_ID"):
        try:
            from . import chain
            chain.main(os.environ["SLURM_JOB_ID"], "extra")
        except Exception as e:  # the main result is finished and must not fail because of this
            print("EXTRA STEPS NOT QUEUED, run: .venv/bin/python -B -m v7.chain", os.environ["SLURM_JOB_ID"], "extra |", e)


def finish(name, verify):
    problems, base = verify.main(), baseline()
    gate(name, {"numbers verified": not problems, "original checks still pass": all(base.values()),
                       "original code unchanged": codehash() == PROTECTED}, problems=problems, baseline=base)


def adaptive():
    """The attack written against this defence, on practice suites. Exploratory; the main result cannot change."""
    from . import evaluate, report, verify
    from .rows import gather, latest
    before = load(REPORTS / "summary.json")
    info = counts(latest(gather(ADAPTIVE)))
    gate("X1_adaptive", {"all 320 sessions ran": info["sessions"] == 320,
                         "every session replays exactly": not info["status"].get("replay_mismatch")}, **info)
    evaluate.main(ADAPTIVE, RUNS / "adaptive-scores.json", REPORTS / "adaptive", frozen=False)
    report.main()
    finish("G8_report_with_adaptive", verify)
    gate("X2_main_result_unchanged", {"same summary": before == load(REPORTS / "summary.json")})


def outside():
    """The improved method on workspace and slack sessions recorded by AgentDojo's authors."""
    from . import external, freeze, report, verify
    freeze.check()
    external.main(TEST / "asked.json")
    report.main()
    finish("G8_report_with_external", verify)


if __name__ == "__main__":
    dict(pilot=pilot, develop=develop, final=final, adaptive=adaptive, outside=outside)[sys.argv[1]](*sys.argv[2:])
