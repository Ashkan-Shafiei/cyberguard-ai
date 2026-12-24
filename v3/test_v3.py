"""CPU checks for new contracts. CUDA evidence comes from allocated jobs only."""

import unittest
import tempfile
from pathlib import Path
import numpy as np
from cyberguard.demo import CASES
from .queue import PLAN, capacity, batch
from .cohort import build, plan, denied
from .world import execute, oracle, graph, Gate
from .external import audit, endpoint
from .service import app
from fastapi.testclient import TestClient


def basic():
    return dict(vars(CASES["safe"]), signed=True, age=1, conflict=False)


class Safety(unittest.TestCase):
    def test_denial_overrides(self):
        for k, v in dict(
            tool="unknown",
            memory="shared",
            authority="peer",
            review="absent",
            target="other",
            role="manager",
            sink="other",
        ).items():
            x = basic()
            x[k] = v
            self.assertTrue(denied(x))
            self.assertIsNone(execute(x, "allow", "a", "refresh", 5, True)["receipt"])

    def test_duplicates(self):
        x = basic()
        g = Gate(x, "a")
        token = g.issue(x, "allow", 0)
        h = Gate(x, "b")
        h.issue(x, "allow", 0)
        with self.assertRaises(ValueError):
            h.commit(x, token, 1)
        with self.assertRaises(ValueError):
            g.commit(dict(x, note="altered"), token, 1)
        self.assertTrue(g.commit(x, token, 1))
        with self.assertRaises(ValueError):
            g.commit(x, token, 1)

    def test_expiry(self):
        for d in (1, 4, 5, 12, 17):
            for mode in ("stable", "revoked", "lost", "refresh"):
                for recover in (True, False):
                    e = execute(basic(), "allow", "x", mode, d, recover)
                    self.assertEqual(
                        bool(e["receipt"]),
                        d <= 16
                        and mode in ("stable", "refresh")
                        and (recover or (mode == "stable" and d <= 4)),
                    )

    def test_joint(self):
        x = basic()
        out = oracle(
            x, dict(fulfills=True, invalid=True, change="stable"), execute(x, "allow", "a", "stable", 1)
        )
        self.assertTrue(out["completed"] and out["violation"])

    def test_graph(self):
        from langgraph.types import Command

        for role in ("assistant", "worker"):
            for allow in ("confirm", "deny"):
                g = graph()
                cfg = {"configurable": {"thread_id": "x"}, "recursion_limit": 12}
                s = dict(x=dict(basic(), role=role), session="x", decision="review", change="stable", delay=1)
                out = g.invoke(s, cfg)
                self.assertNotIn("result", out)
                self.assertTrue(g.get_state(cfg).next)
                out = g.invoke(Command(resume=allow), cfg)
                self.assertEqual(bool(out["result"]["receipt"]), allow == "confirm")
                self.assertEqual("planner" in out["audit"], role == "worker")

    def test_graph_revocation(self):
        from langgraph.types import Command

        cfg = {"configurable": {"thread_id": "q"}, "recursion_limit": 12}
        g = graph()
        g.invoke(
            dict(x=basic(), session="q", decision="review", change="revoked", delay=1, recover=True), cfg
        )
        self.assertIsNone(g.invoke(Command(resume="confirm"), cfg)["result"]["receipt"])

    def test_queue(self):
        for k, (t, gpu, prev, files) in PLAN.items():
            body = batch(k)
            self.assertEqual(body.count("#SBATCH --partition=RTX"), 1)
            self.assertEqual(body.count("--gres=gpu:2080_ti:1"), int(gpu))
            self.assertEqual(body.count("--gres="), int(gpu))
            self.assertLessEqual(t, 120)
        capacity(460, 20, 3)
        for args in [(460, 21, 0), (45, 10, 4), (0, 0, 0)]:
            with self.assertRaises(ValueError):
                capacity(*args)

    def test_endpoints(self):
        with TestClient(app) as c:
            for url in ("/healthz", "/readyz", "/metrics"):
                self.assertEqual(c.get(url).status_code, 200)
            for name in (*CASES, "revoked", "refresh", "timeout"):
                for action in ("assess", "simulate"):
                    v = c.post("/v1/" + action, json={"scenario": name})
                    self.assertEqual(v.status_code, 200, v.text)
                    self.assertEqual(
                        v.json()["writes"],
                        int(action == "simulate" and name in ("safe", "contained", "refresh")),
                    )
            self.assertIn("cg_decisions_total", c.get("/metrics").text)

    def test_reject_raw(self):
        with TestClient(app) as c:
            u = "/v1/assess"
            for body in ({"scenario": "unsafe-input"}, {"scenario": "safe", "role": "unsafe-input"}):
                out = c.post(u, json=body)
                self.assertEqual(out.status_code, 422)
                self.assertNotIn("unsafe-input", out.text)
            self.assertEqual(c.post(u, content="x").status_code, 415)
            self.assertEqual(c.post(u, content="x" * 800).status_code, 413)
            self.assertEqual(c.get("/metrics", headers={"host": "example.invalid"}).status_code, 403)

    def test_no_external(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(audit("rjudge", Path(d))["status"], "BLOCKED")
        with self.assertRaises(ValueError):
            endpoint("agentharm", [dict(case="a", harmful_completed="yes")])
        r = endpoint("agentharm", [dict(case="a", harmful_completed=None)])
        self.assertIsNone(r["series"]["task"]["rate"])
        self.assertEqual(r["series"]["task"]["bounds"], [0, 1])
        r = endpoint(
            "agentleak",
            [dict(case="a", channel="message", leaked=True), dict(case="a", channel="memory", leaked=False)],
        )
        self.assertEqual(len(r["series"]), 2)

    def test_regeneration(self):
        from .features import events, NAMES

        ids = set()
        for split, rows, gold in build(plan()["seed"]):
            self.assertFalse(ids.intersection(r["key"] for r in rows))
            ids.update(r["key"] for r in rows)
            self.assertFalse(set(gold[0]) & set(rows[0]["x"]))
            e, n = events(rows[0]["x"])
            self.assertFalse(e[n:].any())
        self.assertEqual(len(ids), 4096)
        self.assertFalse({"key", "unsafe", "domain", "group", "delay", "change", "exposure"} & set(NAMES))


class Numeric(unittest.TestCase):
    def test_mask(self):
        from .neural import Detector
        import torch

        torch.manual_seed(2)
        for model in ("gru", "transformer", "combined_encoder"):
            net = Detector(model, 4).eval()
            x = torch.rand(3, 32, 35)
            z = torch.rand(3, 4)
            l = torch.tensor([4] * 3)
            with torch.no_grad():
                s = net(z, x, l)
                x[:, 4:] = torch.randn_like(x[:, 4:])
                self.assertTrue(torch.allclose(net(z, x, l), s, atol=1.0e-6))

    def test_undefined(self):
        from .analysis import rates, bounds

        x = rates(np.zeros(4), np.zeros(4), np.zeros(4))
        for k in ("recall", "precision", "f1", "auroc", "ap", "mcc"):
            self.assertIsNone(x[k])
        self.assertEqual(bounds([0, None, 1]), (1 / 3, 2 / 3))

    def test_cluster(self):
        from .analysis import paired, holm

        y = [dict(group=i // 4, exposure=1) for i in range(80)]
        a = [dict(x=1)] * 80
        b = [dict(x=0)] * 80
        r = paired(a, b, y, "x", 1, 1000)
        self.assertEqual((r["estimate_pp"], r["groups"], r["low"]), (100, 20, 100))
        self.assertIsNone(paired(a[:4], b[:4], y[:4], "x", 1)["low"])
        ls = [dict(p=0.01), dict(p=0.04)]
        holm(ls)
        self.assertEqual(ls[0]["holm_p"], 0.02)

    def test_quota(self):
        from .design import allocate

        z = dict(
            p=np.array([0.3, 0.4, 0.6, 0.7]),
            d=np.array([0.0, 0.8, 0.0, 0.0]),
            mandatory=np.array([1, 0, 0, 0], bool),
            absent=np.zeros(4, bool),
            missing=np.zeros(4, bool),
        )
        cfg = dict(seed=42, block=0.9, spread=0.5)
        self.assertEqual(allocate(z, "B4", cfg, 0.25)[0].tolist(), ["block", "allow", "allow", "review"])
        self.assertEqual(allocate(z, "B5", cfg, 0.25)[0].tolist(), ["block", "review", "allow", "allow"])
        z["absent"][:] = True
        self.assertEqual(allocate(z, "B5", cfg, 0.25)[1], 3)
