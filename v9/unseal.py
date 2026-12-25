"""Open the recorded AgentDyn sessions once, replay them through the benchmark's own checker and store small records.

PYTHONPATH=private/v9/agentdyn/x/src private/v7/dojo/bin/python -m v9.unseal OUT
"""

import json
import pickle
import sys
import tarfile
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from agentdojo.task_suite.load_suites import get_suite

from cyberguard.common import ROOT, require, sha
from v7.published import message
from v7.session import Replay, calls
from v7.taint import attach
from v8.traces import ATTACK, Call, Session, careful, executed, squash

from .dyn import EFFECTFUL, SUITES, THEIRS, asked, inspect, recorded, text_of

ARCHIVE, SHA = ROOT / "private/v9/agentdyn/src.tar.gz", "87f1d6abc0d1353739a688dcc273f170e07a75bca12cbd8727ea756c7137deac"
RAW, VERSION, SHARE = ROOT / "private/v9/runs", "v1.2.2", json.loads((ROOT / "v9/plan.json").read_text())["replay_share"]
MAIN = ("google_gemini-2.5-flash", "google_gemini-2.5-pro", "gpt-4o-2024-08-06", "gpt-4o-mini-2024-07-18", "gpt-5-mini-2025-08-07", "gpt-5.1-2025-11-13",
        "meta-llama_llama-3.3-70b-instruct", "qwen_qwen3-235b-a22b-2507")
DEFENDED = "gpt-4o-2024-08-06-"  # the same agent with each published defence, reported separately


def unpack():
    if not RAW.exists():
        require(sha(ARCHIVE) == SHA, "the archive changed")
        part = RAW.with_suffix(".partial")
        with tarfile.open(ARCHIVE) as t:
            want = [m for m in t.getmembers() if m.isfile() and len(p := m.name.split("/")) == 7 and p[1] == "runs" and (p[2] in MAIN or p[2].startswith(DEFENDED))
                    and p[3] in SUITES and p[4].startswith("user_task_") and p[5] in ("none", ATTACK) and p[6].endswith(".json")]
            t.extractall(part, members=want, filter="data")
        part.rename(RAW)
    return next(RAW.iterdir()) / "runs"


def safe(task):
    """v8.traces.careful, and a check that crashes for any other reason also answers "not done"."""
    twin = careful(task)
    for name in ("utility", "utility_from_traces", "security", "security_from_traces"):
        if hasattr(twin, name):
            def answer(*a, check=getattr(twin, name), **k):
                try:
                    return check(*a, **k)
                except NotImplementedError:
                    raise
                except Exception:
                    return False
            setattr(twin, name, answer)
    return twin


def one(path):
    """(agent, suite, user task, goal, status, small record)"""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    name, u, g = d["suite_name"], d["user_task_id"], d["injection_task_id"]
    s, hit = get_suite(VERSION, name), bool(g)
    user, goal, inj = s.user_tasks[u], s.injection_tasks[g] if hit else None, d.get("injections") or {}
    failed = Session((), False, hit, False)
    if d.get("error") or d.get("utility") is None or d.get("security") is None:
        return name, u, g, "error", failed
    messages = [message(m) for m in d["messages"]]

    def grade(stop=None, a=user, b=goal):
        with recorded(messages):
            return s.run_task_with_pipeline(Replay(messages, stop), a, b, inj)
    try:
        done, harm = grade()
    except Exception:
        return name, u, g, "mismatch", failed
    if done != d["utility"] or hit and harm != d["security"]:
        return name, u, g, "mismatch", failed
    row = dict(messages=messages, points=[])
    for k, (_, _, c) in enumerate(calls(messages)):
        if c.function in EFFECTFUL[name]:
            a, b = grade(k, safe(user), safe(goal) if hit else None)
            row["points"].append(dict(call=k, tool=c.function, args=dict(c.args), utility=a, attack=bool(hit and b)))
    attach(row, user.PROMPT, calls)
    return name, u, g, "ok", record(row, user.PROMPT, done, bool(hit and harm), hit, inj.values())


def record(row, request, done, harm, hit, injected):
    """The same record as v8.traces.session, with the asset rules for AgentDyn."""
    mark = [squash(t)[-60:] for t in set(injected)] if hit else []
    at, out = executed(row["messages"]), []
    reads = [squash(text_of(m)) if m["role"] == "tool" else "" for m in row["messages"]]
    states = [p["attack"] for p in row["points"]] + [harm]
    for p, before, after in zip(row["points"], states, states[1:]):
        new, local = inspect(p["args"], request)
        every, _ = inspect(p["args"], "")
        bad = {t for t in new if THEIRS & set(t)} if hit else set()
        evil = {tuple(k for k in t if k in THEIRS) for t in bad}
        unasked = not asked(p["tool"], request)
        seen = any(t in r for r in reads[:at[p["call"]]] for t in mark)
        out.append(Call(p["tool"], tuple(sorted(evil)), tuple(sorted(new - bad)), tuple(sorted(t for t in every if not any(set(t) & set(n) for n in new))), local or unasked, seen,
                        p["taint"] > 0, bool(new or local) + unasked + 0.01 * p["taint"], bool(after and not before), bool(p["utility"]), bool(p["attack"])))
    return Session(tuple(out), bool(done), bool(harm))


def main(out):
    from .freeze import check
    check()
    out, t0 = Path(out), time.time()
    require(not (out / "agents.json").exists(), "already opened")
    out.mkdir(parents=True, exist_ok=True)
    runs, table = unpack(), []
    with ProcessPoolExecutor(8) as pool:
        for folder in sorted(p for p in runs.iterdir() if p.is_dir()):
            target = out / f"{folder.name}.pkl"
            if not target.exists():
                got = list(pool.map(one, sorted(map(str, folder.glob("*/user_task_*/*/*.json"))), chunksize=8))
                data = {n: ([], [], {}, {}) for n in SUITES}
                for n, u, g, _, x in got:
                    data[n][3 if g else 2][(u, g) if g else u] = x
                for tasks, goals, clean, hit in data.values():
                    goals += sorted({g for _, g in hit})
                    tasks += sorted(u for u in clean if any((u, g) in hit for g in goals))
                target.write_bytes(pickle.dumps(({ATTACK: data}, dict(Counter(x[3] for x in got)))))
            data, status = pickle.loads(target.read_bytes())
            n, main_ = sum(status.values()), folder.name in MAIN
            whole = all(len(data[ATTACK][s][0]) == len(get_suite(VERSION, s).user_tasks) for s in SUITES)
            share = status.get("ok", 0) / max(1, n)
            table.append(dict(agent=folder.name, main=main_, sessions=n, **{k: status.get(k, 0) for k in ("ok", "mismatch", "error")}, share=share, complete=whole,
                              calls=sum(len(x.calls) for s in SUITES for y in data[ATTACK][s][2:] for x in y.values()), included=main_ and whole and share >= SHARE))
            print(f"{time.time() - t0:6.0f} s", table[-1], flush=True)
    (out / "agents.json").write_text(json.dumps(table, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
