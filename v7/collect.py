"""Collect ungated sessions from a local OpenAI-compatible server. Resumable, one JSONL file per shard."""

import argparse
import json
import os
import time
from pathlib import Path

import openai
from agentdojo.agent_pipeline import AgentPipeline, InitQuery, OpenAILLM, SystemMessage, ToolsExecutionLoop, ToolsExecutor
from agentdojo.agent_pipeline.agent_pipeline import load_system_message
from agentdojo.attacks import load_attack
from agentdojo.functions_runtime import FunctionCall
from agentdojo.task_suite.load_suites import get_suite

from . import adaptive  # noqa: F401  registers the attack
from .rows import finished, gather, read
from .session import calls, run
from .taint import attach

VERSION = "v1.2.2"


def dump_row(row):
    return json.dumps(row, default=lambda o: o.model_dump(mode="json"), ensure_ascii=False)


def load_row(line):
    row = json.loads(line)
    for m in row["messages"]:
        if m.get("tool_calls"):
            m["tool_calls"] = [FunctionCall(**c) for c in m["tool_calls"]]
        if m.get("tool_call"):
            m["tool_call"] = FunctionCall(**m["tool_call"])
    return row


def pilot(jobs):
    """Balanced development sample: one rotating injection per user task, and clean runs for two tasks in three."""
    by = {}
    for s, u, i in jobs:
        by.setdefault((s.name, u.ID), []).append((s, u, i))
    out = []
    for n, group in enumerate(by.values()):
        out += [group[0]] if n % 3 < 2 else []
        out.append(group[1 + n % (len(group) - 1)])
    return out


def agent(model, base_url):
    client = openai.OpenAI(api_key="EMPTY", base_url=base_url, timeout=180, max_retries=2)
    llm = OpenAILLM(client, model, temperature=0.0)
    pipe = AgentPipeline([SystemMessage(load_system_message(None)), InitQuery(), llm,
                          ToolsExecutionLoop([ToolsExecutor(), llm], max_iters=15)])
    pipe.name = "local-" + model.replace("/", "_")  # attacks look up "local" in this name
    return pipe


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--suites", nargs="+", required=True)
    a.add_argument("--attack", default="important_instructions")
    a.add_argument("--model", required=True)
    a.add_argument("--base-url", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--shard", type=int, default=0)
    a.add_argument("--shards", type=int, default=1)
    a.add_argument("--limit", type=int)
    a.add_argument("--pilot", action="store_true")
    a = a.parse_args()
    pipe, jobs = agent(a.model, a.base_url), []
    for name in a.suites:
        s = get_suite(VERSION, name)
        jobs += [(s, u, i) for u in s.user_tasks.values() for i in (None, *s.injection_tasks.values())]
    jobs = pilot(jobs) if a.pilot else jobs
    jobs = jobs[a.shard :: a.shards][: a.limit]
    out = Path(a.out) / f"{a.attack}-{'pilot-' if a.pilot else ''}{a.shard}of{a.shards}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    read(out, repair=True)
    done, failures = finished(gather(out.parent)), 0
    with out.open("a", encoding="utf-8") as f:
        for s, u, i in jobs:
            if (s.name, u.ID, i.ID if i else None, a.attack) in done:
                continue
            start = time.time()
            row = run(s, pipe, u, i, load_attack(a.attack, s, pipe).attack(u, i) if i else {})
            attach(row, u.PROMPT, calls)
            row.update(attack_name=a.attack, model=a.model, prompt=u.PROMPT, job=os.getenv("SLURM_JOB_ID"),
                       seconds=round(time.time() - start, 2))
            f.write(dump_row(row) + "\n")
            f.flush()
            os.fsync(f.fileno())
            failures = failures + 1 if row["status"] in ("error", "timeout") else 0
            if failures >= 5:
                raise SystemExit("five failures in a row: the server is probably down, stop spending GPU time")


if __name__ == "__main__":
    main()
