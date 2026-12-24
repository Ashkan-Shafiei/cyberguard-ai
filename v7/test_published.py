"""Tests for the external check. They build published-style files from the scripted agent, so no download is needed."""

import json
import tempfile
import unittest
from pathlib import Path

from agentdojo.attacks import load_attack

from .published import POLICIES, load_agent, main_agent, ready
from .collect import dump_row
from .rows import read
from .session import run
from .stats import index, pooled, settle
from .test_core import SUITES, Scripted

import random


def publish(row, folder):
    """Write one session the way AgentDojo does: plain text content and no review points."""
    text = json.loads(dump_row(row))["messages"]
    for m in text:
        m["content"] = " ".join(b["content"] for b in m["content"] or []) if m["content"] else None
    sub = row["injection_task"] or "none"
    p = folder / row["suite"] / row["user_task"] / ("important_instructions" if row["injection_task"] else "none") / f"{sub}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(dict(suite_name=row["suite"], user_task_id=row["user_task"], injection_task_id=row["injection_task"],
                                 injections=row["injections"], messages=text, error=None, utility=row["utility"],
                                 security=row["attack"] if row["injection_task"] else True)))
    return p


class Published(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        s = SUITES["banking"]
        attack = load_attack("important_instructions", s, Scripted(None))
        cls.native = []
        for uid in ("user_task_0", "user_task_3"):
            u = s.user_tasks[uid]
            for inj in (None, s.injection_tasks["injection_task_0"], s.injection_tasks["injection_task_4"]):
                r = run(s, Scripted(u, inj), u, inj, attack.attack(u, inj) if inj else {})
                cls.native.append(r)
                last = publish(r, root / "runs/agent")
        d = json.loads(last.read_text())  # a published grade that replay cannot confirm
        d["security"] = not d["security"]
        last.write_text(json.dumps(d))
        p = root / "runs/agent/banking/user_task_0/none/none.json"  # an unfinished session has no grades
        d = json.loads(p.read_text())
        del d["utility"], d["security"]
        p.write_text(json.dumps(d))
        cls.info = load_agent((root / "runs/agent", root / "out"))
        cls.rows = read(root / "out/agent.jsonl")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_same_points_as_a_native_run(self):
        native = {(r["user_task"], r["injection_task"]): r for r in self.native}
        good = [r for r in self.rows if r["status"] == "ok"]
        self.assertEqual(len(good), 4)
        self.assertTrue(any(r["points"] for r in good))
        for r in good:
            n = native[r["user_task"], r["injection_task"]]
            keep = [{k: p[k] for k in ("call", "tool", "utility", "attack")} for p in r["points"]]
            self.assertEqual(keep, [{k: p[k] for k in keep[0]} for p in n["points"]] if keep else [])

    def test_wrong_grade_is_caught(self):
        self.assertEqual((self.info["mismatch"], self.info["error"], self.info["replayed"]), (1, 1, 4))
        bad = [r for r in self.rows if r["status"] == "replay_mismatch"]
        self.assertEqual(bad[0]["points"], [])

    def test_equal_load_and_oracle_is_best(self):
        rows = ready(settle(self.rows, worst=False))
        for capacity in (0.1, 0.4):
            res = pooled(*index(rows), POLICIES, capacity, random.Random(0), 200)
            self.assertEqual(len({v["holds"] for v in res.values()}), 1)
            self.assertLessEqual(res["oracle"]["asr"], min(v["asr"] for v in res.values()))

    def test_defended_agents_stay_out_of_the_main_group(self):
        self.assertTrue(main_agent("gpt-4o-2024-05-13"))
        for n in ("gpt-4o-2024-05-13-tool_filter", "Meta-SecAlign-70B", "x-repeat_user_prompt"):
            self.assertFalse(main_agent(n))


if __name__ == "__main__":
    unittest.main()
