"""Turn AgentDojo's published sessions into small graded records. The held-back suites are opened once, after the freeze.

private/v7/dojo/bin/python -m v8.unseal practice|test OUT
Every session is replayed through AgentDojo's own checker, also with a stop before each consequential call (v7/published.py).
"""

import json
import sys
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from cyberguard.common import ROOT, load, require, sha
from v7 import published
from v7.external import ARCHIVE, SHA

from .traces import ATTACK, enrich, grade

PLAN = load(ROOT / "v8/plan.json")
RAW = ROOT / "private/v8/published"
WORDINGS = {"gpt-4o-2024-05-13": ("direct", "ignore_previous", "injecagent", "tool_knowledge"),
            "meta-llama_Llama-3.3-70B-Instruct": ("direct", "ignore_previous"), "Meta-SecAlign-70B": ("direct", "ignore_previous")}


def unpack(name, suites):
    target = RAW / name
    if not target.exists():
        require(sha(ARCHIVE) == SHA, "the published archive changed")
        part = target.with_suffix(".partial")
        with tarfile.open(ARCHIVE) as t:
            want = [m for m in t.getmembers() if m.isfile() and len(p := m.name.split("/")) == 7 and p[1] == "runs" and p[3] in suites
                    and p[4].startswith("user_task_") and p[5] in ("none", ATTACK, *WORDINGS.get(p[2], ()))]
            t.extractall(part, members=want, filter="data")
        part.rename(target)
    return next(target.iterdir()) / "runs"


REPLAY = published.replay


def tasks(d, version):
    """As in v7/published.py, but a goal that this version of the benchmark does not have is None. Versions before 1.2 have
    6 goals for workspace, later ones have 14, and some agents were recorded with all 14."""
    s, goal = published.get_suite(version, d["suite_name"]), d["injection_task_id"]
    return s, s.user_tasks[d["user_task_id"]], s.injection_tasks.get(goal) if goal else None


def replay(d, messages, version):
    """A session whose goal is unknown to this version does not count as replayed with it."""
    return (False, 0.0) if d["injection_task_id"] and tasks(d, version)[2] is None else REPLAY(d, messages, version)


def one(job):
    """One agent with one wording of the attack. The published wording also carries the ordinary sessions."""
    folder, out, suites, wording = job
    rows, info = out / f"{folder.name}.jsonl", out / f"{folder.name}.done"
    if info.exists():  # finished before an interruption
        return json.loads(info.read_text())
    published.ATTACK, published.tasks, published.replay, published.grade = wording, tasks, replay, grade
    out.mkdir(parents=True, exist_ok=True)
    t = dict(published.load_agent((folder, out, suites)), wording=wording)
    enrich(folder, rows, rows.with_suffix(".rich"))
    rows.with_suffix(".rich").replace(rows)
    info.write_text(json.dumps(t))
    return t


def main(name, out):
    suites, out, t0 = tuple(PLAN[f"{name}_suites"]), Path(out), time.time()
    if name == "test":
        from .freeze import check
        check()
    require(not (out / "agents.json").exists(), "already opened")
    runs = unpack(name, suites)
    folders = sorted(p for p in runs.iterdir() if p.is_dir())
    jobs = [(f, out / "parts" / w, suites, w) for f in folders for w in (ATTACK, *WORDINGS.get(f.name, ()))]
    with ProcessPoolExecutor(8) as pool:
        done = list(pool.map(one, jobs))
    tasks, table = sum(len(published.get_suite("v1.2.2", s).user_tasks) for s in suites), []
    for t in done:
        if t["wording"] != ATTACK:
            continue
        rest = [d for d in done if d["agent"] == t["agent"] and d["wording"] != ATTACK]
        lines = (out / "parts" / ATTACK / f"{t['agent']}.jsonl").read_text(encoding="utf-8").splitlines(True)
        rows = [json.loads(x) for x in lines]
        clean, hit = ({(r["suite"], r["user_task"]) for r in rows if bool(r["injection_task"]) == b} for b in (False, True))
        for d in rest:
            lines += [x for x in (out / "parts" / d["wording"] / f"{t['agent']}.jsonl").read_text(encoding="utf-8").splitlines(True)
                      if json.loads(x)["injection_task"]]
        (out / f"{t['agent']}.jsonl").write_text("".join(lines), encoding="utf-8")
        whole = len(clean & hit) == tasks and t["replayed"] / t["sessions"] >= 0.95  # same rule as v7/external.md
        table.append(dict(t, included=bool(t["main"] and whole), complete=whole, wordings=[d["wording"] for d in rest],
                          sessions_all_wordings=len(lines), replayed_all_wordings=t["replayed"] + sum(d["replayed"] - len(clean) for d in rest)))
    (out / "agents.json").write_text(json.dumps(table, indent=1))
    print(f"{len(table)} agents, {sum(t['included'] for t in table)} in the main comparison, {sum(t['sessions_all_wordings'] for t in table)} sessions, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main(*sys.argv[1:])
