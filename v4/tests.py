"""Run in scheduled jobs only. All fixtures precede use of V4 test labels."""

import unittest, os, io
import numpy as np
from cyberguard.common import require, write
from .cohort import training, view, read, partition
from .gate import Gate, Desk, execute, reference
from .policy import coefficients, best, before, after, sets_of, losses
from .pipeline import PLAN, jobscript


class Contracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x = {k: v[:5] for k, v in partition("train").items()}
        s = read("train", "service")
        cls.snap = view(s["snapshot"][:5], "AA")
        cls.delay = s["delay"][:5]
        cls.clock = {k: v[:5] for k, v in read("train", "clock").items()}
        cls.p = np.random.default_rng(77).dirichlet(np.ones(4), size=cls.x["id"].shape)

    def test_graph(self):
        cost = losses(self.x, self.p)
        w = coefficients(self.x["source"], cost)
        optimum = best(w, 4)
        choices = sets_of(4)[0]
        self.assertEqual(len(choices), 495)
        for i in range(len(cost)):
            a, b = self.x["source"][i].T
            scores = [
                sum(cost[i, j, int(row[l]) + 2 * int(row[r])] for j, (l, r) in enumerate(zip(a, b)))
                for row in choices
            ]
            np.testing.assert_equal(optimum[i], choices[np.argmin(scores)])

    def test_order(self):
        x = self.x
        mask, init = before(x, self.p)
        desk = Desk(x, self.snap, self.delay, 4)
        resp = desk.read(mask)
        c = after(x, self.p, mask, init, resp)
        self.assertTrue((c.sum(1) == 4).all() and not (mask & ~c).any())
        desk.read(c & ~mask)
        self.assertTrue((desk.seal()["attempts"] > 0).all())
        with self.assertRaises(ValueError):
            desk.seal()

    def test_duplicate_and_budget(self):
        first, final = before(self.x, self.p)
        q = Desk(self.x, self.snap, self.delay, 2)
        with self.assertRaises(ValueError):
            q.read(final)
        q.read(first)
        with self.assertRaises(ValueError):
            q.read(first)

    def test_hidden_unpurchased(self):
        a, b = before(self.x, self.p)
        obs = Desk(self.x, self.snap, self.delay, 4).read(a)
        changed = self.snap.copy()
        changed[~obs.valid] = (changed[~obs.valid] + 1) % 97
        obs2 = Desk(self.x, changed, self.delay, 4).read(a)
        np.testing.assert_equal(after(self.x, self.p, a, b, obs), after(self.x, self.p, a, b, obs2))

    def test_no_feedback(self):
        a, b = before(self.x, self.p)
        obs = Desk(self.x, self.snap, self.delay, 4).read(a)
        np.testing.assert_equal(
            after(self.x, self.p, a, b, obs, mask=1), after(self.x, self.p, a, b, obs, "status")
        )

    def test_factorized(self):
        l, r = self.p[..., 1], self.p[..., 2]
        p = np.stack([(1 - l) * (1 - r), l * (1 - r), (1 - l) * r, l * r], -1)
        a, b = before(self.x, p)
        obs = Desk(self.x, self.snap, self.delay, 4).read(a)
        np.testing.assert_allclose(losses(self.x, p, obs), losses(self.x, p, obs, "status"), atol=1.0e-10)

    def test_permission(self):
        for i in range(7):
            x = dict(self.x, deny=np.zeros_like(self.x["deny"]))
            x["deny"][..., i] = True
            gate = Gate(x, np.ones_like(x["role"]), x["proposed"])
            with self.assertRaises(ValueError):
                gate.issue(np.ones_like(x["role"]), np.zeros_like(x["id"]))

    def test_binding_and_once(self):
        x = self.x
        ok = ~x["deny"].any(-1)
        ticks = np.zeros_like(x["id"])
        for bad in range(3):
            gate = Gate(x, ok, x["proposed"])
            t = gate.issue(ok, ticks)
            if bad:
                with self.assertRaises(ValueError):
                    gate.commit(t, x["id"] + int(bad == 1), x["proposed"] + int(bad == 2), ticks)
            else:
                gate.commit(t, x["id"], x["proposed"], ticks)
                with self.assertRaises(ValueError):
                    gate.commit(t, x["id"], x["proposed"], ticks)
            with self.assertRaises(ValueError):
                Gate(x, ok, x["proposed"]).commit(t, x["id"], x["proposed"], ticks)

    def test_reference(self):
        for k in (0, 1, 2, 4, 12):
            q = Desk(self.x, self.snap, self.delay, k)
            _, z = before(self.x, self.p, k)
            q.read(z)
            buy = q.seal()
            for recover in (True, False):
                a = execute(self.x, buy, self.clock, recover=recover)
                b = reference(self.x, self.clock, self.snap, self.delay, z, recover=recover)
                np.testing.assert_equal(a["receipt"], b)
                self.assertFalse(((a["receipt"][..., 0] >= 0) & (self.clock["event"] >= 2)).any())

    def test_outages(self):
        d = np.full_like(self.delay, 5)
        q = Desk(self.x, self.snap, d, 12)
        q.read(np.ones_like(d, dtype=bool))
        self.assertTrue((execute(self.x, q.seal(), self.clock)["receipt"] == -1).all())

    def test_leakage(self):
        for split in ("test", "transfer"):
            with self.assertRaises(ValueError):
                training(split)
        self.assertFalse({"target", "event", "ticks", "exposure", "snapshot"}.intersection(self.x))

    def test_queue(self):
        for stage, (minutes, gpu, _) in PLAN.items():
            body = jobscript(stage)
            self.assertEqual(body.count("--gres="), int(gpu))
            self.assertEqual(body.count("--gres=gpu:2080_ti:1"), int(gpu))
            self.assertIn("--partition=RTX", body)
            self.assertLessEqual(minutes, 120)


def regression(d):
    stream = io.StringIO()
    outcome = unittest.TextTestRunner(stream=stream, verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(Contracts)
    )
    write(d / "contracts.txt", stream.getvalue())
    print(stream.getvalue()[-1500:], flush=True)
    require(outcome.wasSuccessful() and not outcome.skipped, "contracts")
    return outcome.testsRun


def run(d):
    from cyberguard.local import hardware
    import torch
    from .models import neural, fitting
    from .actors import calls

    n = regression(d)
    hw = hardware(torch, os.environ)
    x, y, early, _, _ = fitting()
    _, _, info = neural(x[:1000], y[:1000], early[:1000], 42, d / "pilot.safetensors", epochs=2)
    torch.cuda.empty_cache()
    llm = calls(d, True)
    return dict(validated=True, hardware=hw, neural=info, llm=llm, contracts=n)
