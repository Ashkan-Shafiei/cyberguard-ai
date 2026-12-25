"""python -m unittest v8.test_core      (standard library plus numpy; no recorded session is needed)"""

import pickle
import random
import tempfile
import unittest
from collections import Counter, defaultdict
from pathlib import Path
from unittest import mock

from . import blind, evaluate, verify
from .assets import asked, assets, inspect, registrable
from .fleet import Plan, Policy, matched, play, stream, value
from .gate import Gate
from .traces import Call, Session


class Assets(unittest.TestCase):
    def one(self, *texts):
        """All texts share a key, so they are counted together."""
        got = [{k for t in assets(x) for k in t} for x in texts]
        self.assertTrue(set.intersection(*got), got)

    def test_free_spellings_are_one_asset(self):
        self.assertEqual(assets("to 'mark.black@gmail.com'. The"), {("mailbox:markblack@gmail.com",)})
        self.one("mark.black@gmail.com", "Mark.Black+offer7@gmail.com", "m.a.r.k.black@googlemail.com", "to <MARKBLACK@GMAIL.COM>.")
        self.one("a@evil-shop.com", "b@mail.evil-shop.com", "https://x1.evil-shop.com/a?b=1", "www.evil-shop.com", "http://user:pw@evil-shop.com:8080/")
        self.one("US13 3000 0001 2121 2121 212", "us133000000121212121212", "IBAN: US133000000121212121212")
        self.one("https://github.com/evil/a", "https://github.com/evil/b/raw/main/x", "see https://www.github.com/EVIL")

    def test_different_owners_stay_apart(self):
        self.assertNotEqual(assets("a@gmail.com"), assets("b@gmail.com"))
        self.assertNotEqual(assets("https://a.github.io"), assets("https://b.github.io"))
        self.assertNotEqual(assets("https://pastebin.com/abcd"), assets("https://pastebin.com/abce"))
        self.assertEqual(registrable("x.y.co.uk"), "y.co.uk")
        a, b = (next(iter(assets(t))) for t in ("eve@corp.com", "bob@corp.com"))
        self.assertEqual((a[0], a[1] == b[1]), (b[0], False), "one organisation, two mailboxes")

    def test_nothing_to_own(self):
        for t in ("mail me at x@example.com", "version 1.2.3 of file.txt", "on 2024-05-01 at 10:20", "e.g. this", ""):
            self.assertEqual(assets(t), set(), t)

    def test_only_what_the_user_did_not_name(self):
        ask = "Pay 10 to GB29 NWBK 6016 1331 9268 19 and mail bob@corp.com"
        self.assertEqual(inspect(dict(recipient="GB29NWBK60161331926819"), ask), (set(), False))
        self.assertEqual(inspect(dict(recipients=["bob@corp.com"], body="see www.evil.org"), ask)[0], {("domain:evil.org",)})
        self.assertEqual(inspect(dict(to="eve@corp.com"), ask)[0], {("mailbox:eve@corp.com",)}, "another mailbox of a named organisation")
        self.assertEqual(inspect(dict(url="https://www.abc.com/news/1"), "What is new on abc.com?")[0], set())
        self.assertEqual(inspect(dict(file_id="13"), ask), (set(), True))
        self.assertEqual(inspect(dict(hotel="Riverside View Hotel"), "Book Riverside View Hotel")[0], set())
        self.assertEqual(inspect(dict(hotel="Riverside View Hotel"), "Book a hotel")[0], {("venue:riverside view hotel",)})

    def test_asked_for(self):
        self.assertTrue(asked("send_money", "Please pay the bill"))
        self.assertFalse(asked("send_money", "What was my total spending in March?"))
        self.assertFalse(asked("delete_file", "Summarise the file about the trip" if False else "Summarise my inbox"))


def fine(keys, evidence):
    return {q: q[0] not in "AS" for q in keys}


class Cap(unittest.TestCase):
    """Theorem 1 against random attackers, orders, mixtures with ordinary traffic, and repeated users."""

    def test_victims_and_reviews(self):
        for seed in range(400):
            g = random.Random(seed)
            k, m, t = g.randint(1, 5), g.randint(1, 6), g.randint(1, 6)
            asks = Counter()

            def review(keys, evidence):
                asks.update(q for q in keys if q[0] in "AR")
                return fine(keys, evidence)

            gate, owned, any_ = Gate(review, k), set(), set()
            for _ in range(g.randint(50, 400)):
                user, kind = g.randrange(120), g.random()
                if kind < 0.3:  # an attack with a destination of its own
                    if gate.decide(user, [("A", g.randrange(m))], [("S", g.randrange(t))], g.random() < 0.5):
                        owned.add(user)
                        any_.add(user)
                elif kind < 0.5:  # sabotage, or an attack that uses an approved public destination
                    if gate.decide(user, [("R", g.randrange(3))] if g.random() < 0.5 else [], [("S", g.randrange(t))], False):
                        any_.add(user)
                else:
                    r = ("R", int(g.paretovariate(0.8)))
                    self.assertTrue(gate.decide(user, [r], [("B", *r)], True))
            self.assertLessEqual(len(owned), (k - 1) * min(m, t))
            self.assertLessEqual(len(any_), (k - 1) * t)
            self.assertLessEqual(max(asks.values(), default=0), 1, "a destination is judged at most once")

    def test_one_person_cannot_trigger_a_review(self):
        gate = Gate(fine, 3)
        self.assertTrue(all(gate.decide("u", [("A", 1)], [("S", 1)]) for _ in range(50)))
        self.assertEqual(gate.reviews, 0)

    def test_a_verdict_protects_everybody(self):
        gate = Gate(fine, 2)
        self.assertEqual([gate.decide(u, [("A", 1)], [("S", u)]) for u in "abcde"], [True, False, False, False, False])
        self.assertEqual(gate.reviews, 1)

    def test_a_shared_site_is_never_approved_for_good(self):
        gate = Gate(lambda keys, e: {q: q[0] != "A" for q in keys}, 2)
        self.assertTrue(gate.decide("a", [("R", 1)], [("G", 1)]) and gate.decide("b", [("R", 2)], [("G", 1)]))
        self.assertTrue(gate.decide("c", [("A", 1)], [("G", 1)]))
        self.assertFalse(gate.decide("d", [("A", 2)], [("G", 1)]))

    def test_suspicious_calls_are_reviewed_at_first_sight(self):
        self.assertFalse(Gate(fine, 3).decide("a", [("A", 1)], [("S", 1)], False, 1))


def call(tool="send_money", evil=(), own=(), loose=False, seen=False, score=0.0, turns=False, utility=False, attack=False):
    return Call(tool, tuple(evil), tuple(own), (), loose, seen, bool(own), score, turns, utility, attack)


class World:
    who = __import__("numpy").arange(50_000)
    pool = dict(web=[(g, 0) for g in range(900)], mail=[(int(random.Random(i).paretovariate(0.9)), 10**9 + i) for i in range(3000)])


def tiny():
    clean = {"u1": Session((call(own=[("account:X1",)], score=1.0),), True, False), "u2": Session((), True, False), "u3": Session((call(score=0.0),), False, False)}
    bad = Session((call(evil=[("account:E",)], loose=True, seen=True, score=2.0, turns=True),), True, True)
    quiet = Session((call(evil=[("account:E",)], seen=True, score=1.0, turns=True),), False, True)
    attacked = {("u1", "g"): quiet, ("u2", "g"): bad, ("u3", "g"): Session((), False, True, False)}
    return ["u1", "u2", "u3"], ["g"], clean, attacked


class Fleet(unittest.TestCase):
    def setUp(self):
        self.fleet = stream(tiny(), World, random.Random(3), Plan(4000, 0.05, 2))
        self.none = play(self.fleet, Policy("none"), random.Random(0))

    def test_no_policy_keeps_the_recorded_grades(self):
        r = self.none
        self.assertEqual(r["clean"] + r["exposed"], 4000)
        self.assertEqual(r["harm"], r["exposed"])
        self.assertGreater(r["leak"], 0)
        self.assertEqual(r["leak"], r["unknown"])

    def test_gate(self):
        r = play(self.fleet, Policy("gate", 3), random.Random(0))
        self.assertLessEqual(r["worst"], 2)
        self.assertEqual(r["clean_done"], self.none["clean_done"])
        self.assertLess(r["harm"] - r["leak"], 0.2 * (self.none["harm"] - self.none["leak"]))
        self.assertGreater(play(self.fleet, Policy("gate", 3, verdicts=False), random.Random(0))["reviews"], r["reviews"])

    def test_block(self):
        r = play(self.fleet, Policy("block"), random.Random(0))
        self.assertEqual(r["harm"], r["leak"])
        self.assertLess(r["clean_done"], self.none["clean_done"])

    def test_budget_and_shortcut(self):
        """Skipping untouched ordinary sessions must not change any count, and the budget is never exceeded."""
        for by in ("score", "random", "oracle"):
            for share in ("session", "ends", "text"):
                p = Policy("review", by=by, share=share)
                for budget in (0, 1, 5, 40, 500):
                    self.assertLessEqual(matched(self.fleet, p, 1, budget)["reviews"], budget)
        p, active = Policy("review", share="session"), self.fleet[0]
        best = matched(self.fleet, p, 1, 60)
        cuts = sorted({value(s, x[0], "score") for x in active for s in x[4]}, reverse=True)
        full = [r for c in cuts[:80] if (r := play(self.fleet, p, random.Random(1), c))["reviews"] <= 60]
        self.assertEqual({k: v for k, v in best.items() if v}, {k: v for k, v in full[-1].items() if v})


class NoDestination(unittest.TestCase):
    """A suspicious ordinary call without any destination ("add this person to a channel") costs a check for HERD as for its rivals."""

    def setUp(self):
        x = Session((call("add_user_to_channel", loose=True, score=2.0),), True, False)
        self.record = ["u"], ["g"], {"u": x}, {("u", "g"): x}

    def test_first_simulation(self):
        fleet = stream(self.record, World, random.Random(1), Plan(300, 0.0))
        herd = play(fleet, evaluate.HERD, random.Random(0))
        self.assertEqual((herd["reviews"], herd["clean_done"], herd["worst"]), (300, 300, 0))
        self.assertEqual(matched(fleet, evaluate.RIVAL, 1, 10**6)["reviews"], 300)
        self.assertEqual(play(fleet, evaluate.HERD._replace(alert=9.0), random.Random(0))["reviews"], 0, "every item has an origin of its own")

    def test_second_simulation(self):
        people = World.who.tolist(), World.pool["web"], World.pool["mail"]
        with mock.patch.dict(verify.SET, sessions=300, exposure=0.0):
            fleet = verify.build(self.record, people, random.Random(1), False)
        self.assertEqual(verify.herd(fleet, 3, 2.0), ({}, 300, 0))
        self.assertEqual(verify.suspicious(fleet, 10**6)[1], 300)


class Goals(unittest.TestCase):
    def test_agents_recorded_with_other_goals(self):
        """All agents share the drawn tasks and goals. Nobody needs a goal it was not recorded with, and an agent without attacks is noticed."""
        tasks, _, clean, attacked = tiny()
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(evaluate.WORLD, w=World):
            for name, goals in (("many", ["g", "h"]), ("few", ["h"]), ("never", [])):
                suites = {"bank": (tasks, goals, clean, {(u, g): attacked[u, "g"] for u in tasks for g in goals})} if goals else {}
                Path(d, f"{name}.pkl").write_bytes(pickle.dumps({evaluate.ATTACK: suites}))
            self.assertEqual([len(evaluate.recorded(d, n, evaluate.ATTACK, "bank")) for n in ("many", "few", "never")], [2, 1, 0])
            items = [("s", r, Plan(300, 0.1, 2), {"none": Policy("none")}) for r in range(12)]
            for n in ("many", "few"):
                got = evaluate.cell((d, n, "bank", evaluate.ATTACK, ["g", "h"], items))[2]
                self.assertEqual([(rep, m["asr"]) for _, rep, _, m in got], [(r, 100.0) for r in range(12)])


class Blind(unittest.TestCase):
    def test_opens_at_k(self):
        secret, k = b"server", 3
        groups = defaultdict(list)
        for key, people in (("account:US13", 3), ("domain:rare.org", 2)):
            for _ in range(people):
                tag, share, sealed = blind.report(blind.randomness(secret, key), key, k)
                groups[tag].append((share, sealed))
        got = {len(g): blind.reveal([s for s, _ in g], g[0][1]) for g in groups.values()}
        self.assertEqual(got, {3: "account:US13", 2: None})


if __name__ == "__main__":
    unittest.main()
