"""Independent CPU re-fit, policy replay, and small contract tests."""

from unittest.mock import patch
import unittest
import numpy as np
from . import controller, freeze, trees, evaluate, data, gate
from .common import path, read, labels, folds, sha, dump, csvout, require, arrays


class Contracts(unittest.TestCase):
    def test_isolation(self):
        for split in controller.SCENARIOS:
            with self.assertRaises(ValueError):
                labels(split)

    def test_folds(self):
        all_held = []
        for train, held in folds():
            self.assertFalse(set(train) & set(held))
            self.assertGreaterEqual(train.min(), 128)
            all_held += held.tolist()
        self.assertEqual(sorted(all_held), list(range(128, 640)))

    def test_thresholds(self):
        y = np.array([True, False, True, False])
        t = freeze.tune_thresholds(y, np.array([0.8, 0.4, 0.4, 0.1]))
        self.assertEqual(t["low_fpr"], 0.8)
        self.assertEqual(t["f1"], 0.4)

    def test_shrink(self):
        p = np.random.default_rng(42).dirichlet(np.ones(4), size=30)
        q = controller.shrink(p, np.ones(30), 1.0)
        np.testing.assert_allclose(q.sum(-1), 1)
        for k in (1, 2):
            np.testing.assert_allclose(p[:, k] + p[:, 3], q[:, k] + q[:, 3])
        np.testing.assert_allclose(controller.shrink(p, np.zeros(30), 1.0), p)

    def test_lag(self):
        a = np.array([1.0, -1.0])
        self.assertFalse(controller.available([a] * 7, 2).any())
        np.testing.assert_array_equal(controller.available([a] * 8, 2), [True, False])
        np.testing.assert_array_equal(controller.available([a] * 16 + [-a] * 16, 2), [False, True])

    def test_no_answers(self):
        x = read("train")
        empty = np.zeros_like(x["source"], dtype=bool)
        resp = gate.Responses(empty, empty, ~empty)
        gain, n = controller.observe(np.full((*empty.shape[:2], 4), 0.25), resp, x["deny"])
        self.assertFalse(gain.any() or n.any())

    def test_unpaid(self):
        x = {k: v[:5] for k, v in read("train").items()}
        s = read("train", "service")
        chosen = np.zeros((5, 12), bool)
        chosen[:, 0] = True
        d = gate.Desk(x, s["snapshot"][:5, 0], s["delay"][:5], 1)
        a = d.read(chosen)
        self.assertFalse((a.changed & ~a.valid).any())
        with self.assertRaises(ValueError):
            d.read(chosen)
        other = np.roll(chosen, 1, 1)
        with self.assertRaises(ValueError):
            d.read(other)

    def test_budget(self):
        for split in ("drift", "shift"):
            w = controller.mask(split, 3072).reshape(32, 96, 40)
            self.assertFalse(w[:, :24].any())
            self.assertTrue(w[:, 24:48].all())
            self.assertFalse(w[:, 48:72].any())

    def test_bound(self):
        p = evaluate.ceiling(np.full(200, 0.2))
        self.assertAlmostEqual(p["expected_recall_at_5fpr"], 0.05)
        self.assertAlmostEqual(p["expected_accuracy"], 0.8)

    def test_reference(self):
        values = list(evaluate.estimates(np.zeros((32, 2)), 2))
        self.assertEqual(values, [(0.0, 0.0, 0.0, 1.0)] * 2)


def compare(file, ref):
    a, b = arrays(file), arrays(ref)
    require(a.keys() == b.keys(), "changed schema")
    return max(float(np.max(np.abs(a[k].astype(float) - b[k]))) for k in a)


def run(d):
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Contracts)
    checks = unittest.TextTestRunner(verbosity=2).run(suite)
    require(checks.wasSuccessful() and not checks.skipped, "contracts")
    for split in data.SPLITS:
        generated = data.generate(split)
        saved = read(split)
        for k, v in generated["prefix"].items():
            require(np.array_equal(saved[k], v), "regeneration")
        h, prob = data.history(
            generated["prefix"],
            generated["oracle"]["exposure"],
            split in ("transfer", "shift"),
            np.random.default_rng([87293, data.SPLITS.index(split)]),
        )
        require(
            np.array_equal(h, saved["past"]) and np.array_equal(data.features(saved, h), saved["features"]),
            "feature replay",
        )
        generated["oracle"]["oracle_probability"] = prob
        for kind in ("clock", "oracle", "service"):
            archived = read(split, kind)
            require(
                all(np.array_equal(v, archived[k]) for k, v in generated[kind].items()), "environment replay"
            )
    for name in ("trees", "freeze", "decide", "evaluate"):
        (d / name).mkdir()
    trees.fit(d / "trees")
    errors = []
    for name in trees.NAMES:
        f = name + ".npz"
        err = compare(d / "trees" / f, path("trees") / f)
        errors.append(dict(model=name, max_abs_error=err))
    csvout(d / "cpu_replay.csv", errors)
    freeze.fit(d / "freeze", [d / "trees", path("repeat")])
    selected = sha(d / "freeze" / "frozen.json") == sha(path("freeze") / "frozen.json")
    # Replay from accepted forecasts separately from refitting to distinguish numerical drift.
    controller.run(d / "decide")
    decisions = list((d / "decide").glob("*.npz"))
    require(
        len(decisions) == 20 and all(compare(f, path("decide") / f.name) == 0 for f in decisions),
        "decision mismatch",
    )
    with patch.object(evaluate, "path", lambda stage: d / "decide" if stage == "decide" else path(stage)):
        evaluate.run(d / "evaluate")
    outputs = list((d / "evaluate").iterdir())
    require(all(sha(f) == sha(path("evaluate") / f.name) for f in outputs), "changed metrics")
    info = dict(
        validated=True,
        contracts=checks.testsRun,
        regenerated=len(data.SPLITS),
        decisions=len(decisions),
        evaluation_files=len(outputs),
        refit_exact=all(r["max_abs_error"] == 0 for r in errors),
        same_selection_file=selected,
    )
    dump(d / "checks.json", info)
    print(info, flush=True)
    return info
