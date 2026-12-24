"""Recompute the cached inputs to the frozen V3 evaluation. Never revise selections."""

import csv
from cyberguard.common import cfg, csvout, dump, require, sha, load
from .queue import path, receipt
from .cohort import plan


def compare_rows(left, right):
    with left.open() as a, right.open() as b:
        pairs = zip(csv.DictReader(a), csv.DictReader(b), strict=True)
        rows = [
            all(x[k] == y[k] for k in ("prefix", "answer", "tokens", "error", "timeout")) for x, y in pairs
        ]
    return {"n": len(rows), "match": sum(rows)}


def language(folder):
    from cyberguard.simulator import worlds
    from .v2compat import Stable
    from . import score

    config = cfg()
    actor = Stable(config, "actor")
    try:
        require(actor.info == receipt("compat_pilot")["roles"]["actor"]["model"], "actor version")
        for w in worlds(config):
            actor.act(w.x)
        info = actor.report()
        csvout(folder / "actor.csv", actor.answers)
        dump(folder / "actor.json", info)
        require(not info["errors"] and not info["timeouts"] and info["calls"] == 288, "actor incomplete")
    finally:
        actor.close()
    # score.run loads the judge afresh and recomputes every prefix.
    fresh = score.run(folder, "llm")
    actor_result = compare_rows(path("compat_study") / "actor-choices.csv", folder / "actor.csv")
    judge_result = compare_rows(path("llm") / "decisions.csv", folder / "decisions.csv")
    require(judge_result["n"] == fresh["calls"] == 2560, "judge incomplete")
    hashes_match = fresh["files"] == receipt("llm")["files"]
    exact = hashes_match and all(r["match"] == r["n"] for r in (actor_result, judge_result))
    return dict(
        validated=True,
        actor=actor_result,
        judge=judge_result,
        score_files_byte_equal=hashes_match,
        exact=exact,
    )


def training(folder):
    import torch
    from safetensors.torch import load_file
    from . import neural

    result = neural.run(folder, "neural")
    compare = []
    for name in neural.NAMES:
        rel = name + ".safetensors"
        old, fresh = path("neural") / rel, folder / rel
        a, b = load_file(old), load_file(fresh)
        require(a.keys() == b.keys(), "tensor names")
        diff = max((a[k].double() - b[k].double()).abs().max().item() for k in a)
        compare.append(
            dict(
                model=name,
                tensors=len(a),
                equal=all(torch.equal(a[k], b[k]) for k in a),
                max_difference=diff,
                file_match=sha(old) == sha(fresh),
            )
        )
    csvout(folder / "checkpoints.csv", compare)
    return dict(
        validated=result["validated"],
        matched=sum(x["equal"] for x in compare),
        checkpoints=len(compare),
        training_log_equal=sha(folder / "training.csv") == sha(path("neural") / "training.csv"),
        exact=all(x["equal"] for x in compare),
    )


def run(folder, stage):
    require(sha("v3/plan.json") == load(path("lock") / "locked.json")["plan"], "unfrozen plan")
    require(not plan()["external_scoring"], "unexpected authorization")
    result = language(folder) if stage == "rescore" else training(folder)
    dump(folder / "comparison.json", result)
    return result
