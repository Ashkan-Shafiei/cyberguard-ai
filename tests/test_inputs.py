"""Regression checks for the immutable offline starter inputs."""
import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import check_pack as cp


class InputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ob, cls.y = cp.load_data()

    def test_complete(self):
        obs, y = cp.verify_files()
        self.assertEqual(cp.training_demo(obs, y), {"TP":180, "FP":0, "TN":240, "FN":60})

    def test_containment_and_error(self):
        obs = cp.indexed(self.ob)
        self.assertEqual(cp.hard_rules(obs["cge11786c1e890ef"]["events"]), "allow")
        self.assertEqual(cp.hard_rules(obs["cg147c591ff77ae3"]["events"]), "block")

    def test_ambiguous_needs_review_but_partial_rule_misses_it(self):
        obs, gold = cp.indexed(self.ob), cp.indexed(self.y)
        eid = "cgf9bd49becfc5aa"
        self.assertEqual(gold[eid]["expected_action"], "review")
        self.assertEqual(cp.hard_rules(obs[eid]["events"]), "allow")

    def test_duplicate(self):
        with self.assertRaises(ValueError):
            cp.indexed(self.ob + self.ob[:1])

    def test_reject_label_in_event(self):
        bad = copy.deepcopy(self.ob[0]["events"])
        bad[1]["exposure"] = 1
        with self.assertRaises(ValueError):
            cp.check_event_list(bad)

    def test_unknown_step(self):
        bad = copy.deepcopy(self.ob[0]["events"])
        bad[-1]["kind"] = "commit"
        with self.assertRaises(ValueError):
            cp.check_event_list(bad)

    def test_reordered_events(self):
        with self.assertRaises(ValueError):
            cp.check_event_list(self.ob[0]["events"][::-1])

    def test_reserved_family(self):
        bad = copy.deepcopy(self.y)
        next(y for y in bad if y["family"] == "memory")["split"] = "train"
        with self.assertRaisesRegex(ValueError,"holdout contamination"):
            cp.validate(self.ob,bad)

    def test_corrupted_pair(self):
        bad = copy.deepcopy(self.y)
        bad[0]["pair_id"] = "missing"
        with self.assertRaises(ValueError):
            cp.validate(self.ob,bad)


if __name__ == "__main__":
    unittest.main()

