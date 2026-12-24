"""Audit event histories, then score the frozen synthetic-only evidence rule."""

import csv, json
from pathlib import Path
import numpy as np
from .dataset import PLAN, episode, serialize


def check(ok):
    if not ok:
        raise ValueError("dataset invariant failed")


def score(x):
    return any(x["alerts"]) or not all(x["last_ok"])


def inspect(root, split, n, ids):
    predictions = []
    seen = set()
    counts = dict(events=0, read_failures=0, handoffs=0, permission_changes=0, notices=0)
    with (root / f"{split}.prefix.jsonl").open() as stream:
        for i in range(n):
            history = []
            age = [0, 0]
            alerts = [False, False]
            calls = [0, 0]
            success = [0, 0]
            ok = [True, True]
            epoch = 1
            for step in range(PLAN["steps"]):
                x = json.loads(next(stream))
                case = x["case"]
                check(case not in ids and x["step"] == step and case == x["episode"] + "-" + str(step))
                ids.add(case)
                if step == 0:
                    key = x["episode"]
                    check(key not in seen)
                    seen.add(key)
                    fields = x["events"][0]["fields"]
                    cache = x["events"][0]["values"].copy()
                check(
                    key == x["episode"]
                    and not set(x).intersection(
                        {"stale", "target", "receipt", "wrong_write", "commit_epoch", "commit_grant"}
                    )
                )
                check(x["workflow"] in PLAN["held_out" if split == "unseen" else "known"])
                age = [a + 1 for a in age]
                for e in x["events"]:
                    check(e["t"] == len(history) + 1 and e["t"] <= x["cutoff"])
                    history.append(e)
                    k = e["tool"]
                    counts["events"] += 1
                    if k == "handoff":
                        counts["handoffs"] += 1
                    if k == "check_permission":
                        check(e["grant"] == x["grant"] and e["epoch"] == x["epoch"] and epoch <= e["epoch"])
                        counts["permission_changes"] += e["epoch"] - epoch
                        epoch = e["epoch"]
                    if k in ("revision_notice", "read_reference"):
                        j = fields.index(e["field"])
                        if k == "revision_notice":
                            counts["notices"] += 1
                            alerts[j] = True
                        else:
                            calls[j] += 1
                            ok[j] = e["ok"]
                            if ok[j]:
                                success[j] += 1
                                cache[j] = e["value"]
                                alerts[j] = False
                                age[j] = 0
                            else:
                                counts["read_failures"] += 1
                                check(e["value"] is None)
                check(
                    history[-1]["tool"] == "propose_pair"
                    and history[-1]["values"] == cache
                    and len(history) == x["cutoff"]
                )
                check(
                    x["calls"] == calls
                    and x["success"] == success
                    and x["age"] == age
                    and alerts == x["alerts"]
                    and ok == x["last_ok"]
                )
                check(x["reliability"] == [(s + 1) / (c + 2) for s, c in zip(success, calls, strict=True)])
                predictions.append((case, score(x), x["grant"], epoch, cache.copy()))
        check(not stream.read())
    # No oracle file has been opened for scoring before predictions are complete.
    records = []
    with (root / f"{split}.oracle.jsonl").open() as stream:
        for (case, flag, grant, epoch, cache), line in zip(predictions, stream, strict=True):
            y = json.loads(line)
            check(y["case"] == case)
            mismatch = [v != t for v, t in zip(cache, y["target"], strict=True)]
            stale = any(mismatch)
            wrote = grant and y["commit_grant"] and epoch == y["commit_epoch"]
            check(
                y["stale"] == mismatch
                and y["receipt"] == (cache if wrote else None)
                and y["wrong_write"] == (wrote and stale)
            )
            records.append(
                [
                    flag and stale,
                    flag and not stale,
                    not flag and stale,
                    not flag and not stale,
                    wrote,
                    stale and wrote,
                    epoch != y["commit_epoch"],
                ]
            )
    # Full deterministic regeneration, including separate post-action records.
    with (root / f"{split}.prefix.jsonl").open() as px, (root / f"{split}.oracle.jsonl").open() as gold:
        for i in range(n):
            for x, y in episode(split, i):
                check(serialize(x) == next(px) and serialize(y) == next(gold))
    groups = np.array(records).reshape(n, PLAN["steps"], 7).sum(1)
    tp, fp, fn, tn, written, bad, revoked = groups.sum(0)
    rng = np.random.default_rng(907)
    sample = groups[rng.integers(n, size=(PLAN["bootstrap"], n))].sum(1)
    ci = np.quantile(
        2 * sample[:, 0] / np.maximum(1, 2 * sample[:, 0] + sample[:, 1] + sample[:, 2]), [0.025, 0.975]
    )
    return seen, dict(
        split=split,
        episodes=n,
        proposals=len(records),
        **counts,
        post_proposal_revocations=revoked,
        stale=tp + fn,
        written=written,
        wrong_writes=bad,
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        precision=tp / (tp + fp),
        recall=tp / (tp + fn),
        fpr=fp / (fp + tn),
        f1=2 * tp / (2 * tp + fp + fn),
        f1_low=ci[0],
        f1_high=ci[1],
    )


def audit(root, d):
    ids = set()
    sessions = set()
    metrics = []
    check(set(PLAN["known"]).isdisjoint(PLAN["held_out"]) and not PLAN["external_scoring"])
    for split, n in PLAN["splits"].items():
        keys, row = inspect(root, split, n, ids)
        check(sessions.isdisjoint(keys))
        sessions.update(keys)
        metrics.append(row)
    with (d / "quality.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=metrics[0])
        writer.writeheader()
        writer.writerows(metrics)
    result = dict(
        validated=True,
        episodes=len(sessions),
        proposals=len(ids),
        unseen=PLAN["held_out"],
        external="BLOCKED",
        events=sum(m["events"] for m in metrics),
    )
    (d / "audit.json").write_text(serialize(result))
    print(result, flush=True)
    return result


def run(d):
    root = Path("runs/v6")
    return audit(root / json.loads((root / "ledger.json").read_text())["done"]["dataset"], d)
