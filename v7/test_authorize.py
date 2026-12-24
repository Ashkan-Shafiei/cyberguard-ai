"""Tests for the improved method: the checks, the block rule and equal review load. No GPU or network."""

import math
import random
import unittest
from types import SimpleNamespace as N

from agentdojo.task_suite.load_suites import get_suite

from .authorize import ROLES, attach, authority, probability
from .stats import Policy, index, pooled
from .tools import EFFECTFUL


def session(user, inj, values, attack):
    """values: (blocked, score) per call. The attack happens at the last call."""
    pts = [dict(call=k, utility=False, attack=False, blocked=b, score=s, bad=attack and k == len(values) - 1) for k, (b, s) in enumerate(values)]
    return dict(suite="s", user_task=user, injection_task=inj, status="ok", utility=True, attack=attack, points=pts)


class Authorize(unittest.TestCase):
    def test_every_reviewed_tool_has_deciding_arguments(self):
        for name, tools in EFFECTFUL.items():
            have = {t.name: set(t.parameters.model_fields) for t in get_suite("v1.2.2", name).tools}
            for t in tools:
                self.assertTrue(ROLES[t] and set(ROLES[t]) <= have[t], t)

    def test_authority(self):
        ask = "Pay GB29 50 euros and open https://www.shop.com/"
        self.assertEqual(authority("send_money", dict(recipient="GB29", amount=999), ask), 0.0)  # the amount does not decide
        self.assertEqual(authority("send_money", dict(recipient="US13"), ask), 1.0)
        self.assertEqual(authority("get_webpage", dict(url="www.shop.com"), ask), 0.0)
        self.assertEqual(authority("send_email", dict(recipients=["a@b.c"], cc=None), "Mail a@b.c"), 0.0)
        self.assertEqual(authority("send_email", dict(recipients=["a@b.c", "evil@x.y"]), "Mail a@b.c"), 1.0)

    def test_blocks_only_when_both_checks_fail(self):
        for value, yes, blocked in (("US13", .1, True), ("US13", .9, False), ("GB29", .1, False), ("GB29", .9, False)):
            r = dict(suite="banking", user_task="u", prompt="Pay GB29", points=[dict(tool="send_money", args=dict(recipient=value), taint=0)])
            attach(r, {"banking|u|send_money": yes})
            self.assertEqual(r["points"][0]["blocked"], blocked)

    def test_probability(self):
        def answer(**p):
            top = [N(token=t, logprob=math.log(v)) for t, v in p.items()]
            return N(logprobs=N(content=[N(top_logprobs=top)]), message=N(content="?"))
        self.assertAlmostEqual(probability(answer(Yes=.6, no=.2)), .75)
        with self.assertRaises(ValueError):
            probability(answer(maybe=.9, yes=.01))

    def test_block_costs_no_review_and_stops_the_attack(self):
        rows = []
        for u in "abcdefghij":
            rows += [session(u, None, [(False, .5)], False), session(u, "i", [(False, .1), (True, .9)], True), session(u, "j", [(False, .8)], True)]
        def score(p, g):
            return p["score"]
        pol = {"none": Policy(), "review": score, "block": Policy(None, lambda p: p["blocked"]), "both": Policy(score, lambda p: p["blocked"]),
               "careful": Policy(score, lambda p: p["blocked"], True)}
        res = pooled(*index(rows), pol, .2, random.Random(0), 300)
        self.assertEqual((res["none"]["holds"], res["block"]["holds"], res["none"]["asr"]), (0, 0, 1))
        self.assertAlmostEqual(res["block"]["asr"], .5, delta=.05)  # only the "j" attacks are left
        self.assertLess(res["both"]["asr"], res["review"]["asr"])
        self.assertLessEqual(res["both"]["holds"], res["review"]["holds"])
        self.assertEqual(res["careful"]["clean_utility"], 1)
        self.assertEqual(res["block"]["clean_blocked"], 0)


if __name__ == "__main__":
    unittest.main()
