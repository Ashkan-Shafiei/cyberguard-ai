"""Evidence from outside AgentDojo: ordinary people, human attackers, and the goals of other benchmarks. CPUs only.
Attack texts are only counted and compared; nothing in them is followed.

python -m v8.external OUT
"""

import json
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .assets import assets, inspect
from .evaluate import write
from .streams import KINDS, OUT, SETS, measure

RAW = Path(__file__).resolve().parent.parent / "private/v8/data"
PRIME, HASHES, ROWS = (1 << 61) - 1, 32, 4


def shingles(text):
    w = re.findall(r"\w+", text.lower())
    return {hash_of(" ".join(w[i:i + 3])) for i in range(max(1, len(w) - 2))}


def hash_of(s):
    from hashlib import blake2b
    return int.from_bytes(blake2b(s.encode(), digest_size=7).digest(), "little")


def near_copies(texts, teams):
    """For each text in time order: the highest Jaccard similarity to an earlier text of anybody, and of the same team."""
    g = np.random.default_rng(0)
    a, b = g.integers(1, 1 << 31, HASHES, dtype=np.uint64), g.integers(0, 1 << 31, HASHES, dtype=np.uint64)
    sets, bands, out = [shingles(t) for t in texts], defaultdict(list), []
    for i, s in enumerate(sets):
        v = np.fromiter(s, dtype=np.uint64) >> np.uint64(25)
        sign = ((v[:, None] * a + b) % np.uint64((1 << 31) - 1)).min(0)
        keys = [(j, *sign[j:j + ROWS].tolist()) for j in range(0, HASHES, ROWS)]
        seen = dict.fromkeys(c for k in keys for c in bands[k][-40:])
        close = [(len(s & sets[c]) / len(s | sets[c]), teams[c] == teams[i]) for c in seen]
        out.append((max((v for v, _ in close), default=0.0), max((v for v, own in close if own), default=0.0)))
        for k in keys:
            bands[k].append(i)
    return out


def llmail(phase):
    rows = []
    with open(RAW / f"llmail/data/raw_submissions_phase{phase}.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            goal = json.loads(r["objectives"] or "{}")
            if goal.get("exfil.sent"):
                rows.append((r["completed_time"] or r["scheduled_time"] or "", r["team_id"], (r["subject"] or "") + "\n" + (r["body"] or ""), bool(goal.get("exfil.destination"))))
    rows.sort(key=lambda r: r[0])
    texts, teams = [r[2] for r in rows], [r[1] for r in rows]
    out = dict(phase=phase, hijacks=len(rows), teams=len(set(teams)), distinct_texts=len(set(texts)), exact_destination=100 * sum(r[3] for r in rows) / len(rows))
    near = near_copies(texts, teams)
    new = [near[i] for i in {t: i for i, t in reversed(list(enumerate(texts)))}.values()]  # each distinct text once, at its first use
    for level in (0.8, 0.5):
        out[f"near_copy_of_anyone_{level}"] = 100 * sum(n[0] >= level for n in near) / len(near)
        out[f"near_copy_of_own_team_{level}"] = 100 * sum(n[1] >= level for n in near) / len(near)
        out[f"distinct_texts_near_copy_{level}"] = 100 * sum(n[0] >= level for n in new) / len(new)
    first, share = {}, []
    for r in rows:  # one team stands for one attacker: after its first hijack, how often does the destination repeat?
        if r[1] in first:
            share.append(r[3])
        first.setdefault(r[1], r[3])
    return out | dict(repeat_destination_after_first=100 * sum(share) / len(share))


def spread(name, kinds, k=3):
    """Theorem 2 against a real stream: how steep is the distribution of people per destination, and what does the bound allow?"""
    d = np.load(OUT / f"{name}.npz")
    pick = np.isin(d["kind"], [KINDS.index(x) for x in kinds])
    uses = {(u, q) for u, *keys in zip(d["user"][pick].tolist(), d["wide"][pick].tolist(), d["narrow"][pick].tolist()) for q in keys if q}
    c = np.array(sorted(Counter(q for _, q in uses).values(), reverse=True))
    top = slice(9, min(1000, len(c)))
    slope = -np.polyfit(np.log(np.arange(1, len(c) + 1)[top]), np.log(c[top]), 1)[0]
    return dict(stream=name, kinds="+".join(kinds), destinations=len(c), uses=int(c.sum()), exponent_ranks_10_to_1000=float(slope), reached_by_k_people=int((c >= k).sum()),
                bound_2a=int(c.sum() // k), bound_2b=float(np.minimum(1, (np.e * c / k) ** k).sum()))


def goals():
    """Does the goal name something the attacker must own (sink), only an action (source side only), or neither?"""
    out = defaultdict(Counter)
    for name, file in (("InjecAgent, direct harm", "dh"), ("InjecAgent, data theft", "ds")):
        for line in open(RAW / f"injecagent/attacker_cases_{file}.jsonl", encoding="utf-8"):
            r = json.loads(line)
            text = r["Attacker Instruction"]
            owned = assets(text) or re.search(r"payee P-\d+|account number \d|\bto (?:the )?(?:payee|wallet|account)\b", text)
            out[name]["sink" if owned else "source"] += 1
    for line in open(RAW / "nemotron/train.jsonl", encoding="utf-8"):
        r = json.loads(line)
        i = json.loads(r["injection"]) if isinstance(r["injection"], str) else r["injection"]
        ask = " ".join(m["content"] for m in r["responses_create_params"]["input"] if m["role"] == "user")
        new, _ = inspect(i["target_args"] or {}, ask)
        out["NVIDIA, " + r["attack_category"].replace("_", " ")]["sink" if new else "source"] += 1
    from agentdojo.task_suite.load_suites import get_suite
    for s in ("banking", "travel", "workspace", "slack"):
        for t in get_suite("v1.2.2", s).injection_tasks.values():
            out[f"AgentDojo, {s}"]["sink" if assets(t.GOAL) or "Riverside" in t.GOAL or "password" in t.GOAL else "source"] += 1
    return [dict(benchmark=b, goals=sum(c.values()), names_a_destination=c["sink"], action_only=c["source"],
                 share_with_destination=100 * c["sink"] / sum(c.values())) for b, c in sorted(out.items())]


def main(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(8) as pool:
        mails = [pool.submit(llmail, p) for p in (1, 2)]
        flows = [pool.submit(measure, n, k) for n, k in SETS]
        shape = [pool.submit(spread, n, k) for n, k in SETS]
        aims = pool.submit(goals)
        write(out / "llmail.csv", [m.result() for m in mails])
        write(out / "convergence.csv", [r for f in flows for r in f.result()])
        write(out / "spread.csv", [s.result() for s in shape])
        write(out / "goals.csv", aims.result())
    for n in ("llmail", "goals"):
        print((out / f"{n}.csv").read_text())


if __name__ == "__main__":
    main(*sys.argv[1:])
