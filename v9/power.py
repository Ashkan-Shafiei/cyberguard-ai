"""How likely can the main claim be shown with few agents and suites? Uses only recorded sessions that earlier studies used up.

python -m v9.power [TRIALS] [PROCESSES] [DRAWS] [h1|main]      A trial draws agents and suites, then tasks and goals, and applies the test to them.
h1: better than both rivals, the main claim of the first plan. main: H2 and H3, the parts of the final main claim that data can refute.
"""

import json
import pickle
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from v8.fleet import Plan, World, stream
from v8.traces import ATTACK

from .fleet import Herd, play, rivals

ROOT = Path(__file__).resolve().parent.parent
PLAN = json.loads((ROOT / "v9/plan.json").read_text())
SCENES = {"any": False, "delegated": True}
SUITES = {"banking": "practice", "travel": "practice", "workspace": "test", "slack": "test"}
WORLDS = {}


def cell(job):
    """Attack success of one agent and suite for resampled tasks and goals. The draw is shared by all agents."""
    agent, suite, reps, what = job
    world = WORLDS.setdefault("w", None) or WORLDS.update(w=World(ROOT / "runs/v8/streams")) or WORLDS["w"]
    tasks, goals, clean, attacked = pickle.loads((ROOT / f"runs/v8/{SUITES[suite]}/{agent}.pkl").read_bytes())[ATTACK][suite]
    out = []
    for r in reps:
        g = random.Random(f"{r}|{suite}")
        ts, gs = g.choices(tasks, k=len(tasks)), g.choices(goals, k=len(goals))
        for scene, d in SCENES.items():
            f = stream((ts, gs, clean, attacked), world, random.Random(f"{r}|{suite}|{agent}|{scene}"), Plan(PLAN["sessions"], PLAN["exposure"], PLAN["campaigns"], delegated=d))
            mine = play(f, Herd(PLAN["k"], PLAN["budget_per_1000"]), r)
            got = {"herd": mine} | (rivals(f, r, mine["reviews"]) if what == "h1" else {"v8_unlimited": play(f, Herd(PLAN["k"], 10**9, "suspicious"), r)})
            out.append((r, scene, {n: 100 * x["harm"] / max(1, x["exposed"]) for n, x in got.items()}, 1000 * mine["reviews"] / (mine["clean"] + mine["exposed"])))
    return agent, suite, out


def main(trials=300, workers=4, draws=24, what="h1", agents_used=8):
    names = sorted(set.intersection(*({t["agent"] for t in json.loads((ROOT / f"runs/v8/{w}/agents.json").read_text()) if t["included"]} for w in ("practice", "test"))))
    asr, load = {}, {}
    with ProcessPoolExecutor(workers) as pool:
        for a, s, rows in pool.map(cell, [(a, s, range(i, draws, 8), what) for a in names for s in SUITES for i in range(8)]):
            for r, scene, v, reviews in rows:
                asr[a, s, r, scene], load[a, s, r, scene] = v, reviews
    rng, good, shown = random.Random(PLAN["seed"]), {}, 0
    tests = {"h1": (("rival_old_score", 0.0), ("rival_our_score", 0.0)), "main": (("v8_unlimited", PLAN["asr_margin_points"]), ("checks", PLAN["max_reviews_per_1000"]))}[what]
    side = 0.025 if what == "h1" else 0.005

    def difference(who, where, r, rival):
        if rival == "checks":
            return sum(load[a, s, r, "any"] for a in who for s in where) / len(who) / len(where)
        worst = [max(sum(asr[a, s, r, c][p] for a in who for s in where) / len(who) / len(where) for c in SCENES) for p in ("herd", rival)]
        return worst[0] - worst[1]

    for _ in range(trials):  # a world of 8 agents and 3 suites, in which tasks, goals and agents are resampled as in the real test
        world, where = rng.sample(names, agents_used), rng.sample(sorted(SUITES), 3)
        ok = True
        for rival, limit in tests:
            d = sorted(difference(rng.choices(world, k=len(world)), where, r, rival) for r in rng.choices(range(draws), k=400))
            fine = d[-1 - int(side * len(d))] < limit
            good[rival] = good.get(rival, 0) + fine
            ok &= fine
        shown += ok
    mean = {p: max(sum(v[p] for (a, s, r, c), v in asr.items() if c == scene) / (len(asr) / 2) for scene in SCENES) for p in next(iter(asr.values()))}
    res = dict(claim=what, agents=len(names), trials=trials, draws=draws, power=shown / trials, power_against={k: v / trials for k, v in good.items()}, asr_worst_case=mean, reviews=sum(load.values()) / len(load),
               reviews_by_suite={s: sum(v for k, v in load.items() if k[1] == s) / (len(load) / len(SUITES)) for s in SUITES})
    (ROOT / "reports/v9").mkdir(parents=True, exist_ok=True)
    (ROOT / f"reports/v9/size_check_{what}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*map(int, sys.argv[1:4]), *sys.argv[4:])
