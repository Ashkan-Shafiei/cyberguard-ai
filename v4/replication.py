"""Fresh CPU replay, alternate receipt interpreter, and the locked V4.1 follow-up."""

import csv
import shutil
import time
from pathlib import Path
import numpy as np
from cyberguard.common import sha, load, dump, csvout, require, memory_mib
from . import cohort, experiment, analysis, gate, tests
from .pipeline import path, result, plan

PINNED = {
    "v4/confirmation.py": "97ab8b1958873fbc0643a18a2391924a04c06587eb8021cd567696c934550723",
    "docs/v4/confirmation_protocol.md": "49ced01c08d5e6eb9528c682b8c05d9b3f2adb259e897906914b8fda290ec8e4",
    "v4/models.py": "4c4b2353984d003f620b37060435184f46d03908d14c59537afdb6d49c788378",
}


def equal(a, b):
    require(set(a) == set(b), "changed fields")
    for k in a:
        require(a[k].dtype == b[k].dtype and np.array_equal(a[k], b[k]), "changed array " + k)


def rebuild(d):
    from . import models
    from safetensors.torch import load_file

    x, y, early, mu, sigma = models.fitting()
    with np.load(path("fit") / "preprocess.npz", allow_pickle=False) as t:
        equal(dict(t), dict(mean=mu, scale=sigma))
    fitted = {name: models.classical(name, x[~early], y[~early]) for name in ("logistic", "boost")}
    for seed in plan()["mlp_seeds"]:
        name = f"net_{seed}"
        fitted[name] = load_file(str(path("fit") / (name + ".safetensors")), device="cpu")
    fixed = load(path("fit") / "frozen.json")
    require(fixed["model"] == "mean_logits", "unexpected selected model")

    def score(prefix, all_models=False):
        z = (models.matrix(prefix) - mu) / sigma
        if all_models:
            predictions = models.logits(fitted, z)
        else:
            predictions = {
                "mean_logits": np.stack(
                    [models.forward(fitted[f"net_{s}"], z) for s in plan()["mlp_seeds"]]
                ).mean(0)
            }
        p = {
            k: models.probs(v, fixed["temperatures"][k]).reshape((*prefix["id"].shape, 4))
            for k, v in predictions.items()
        }
        return p if all_models else p[fixed["model"]]

    report = []
    for split in ("test", "transfer"):
        prefix = cohort.partition(split)
        recomputed = score(prefix, True)
        require(np.array_equal(score(prefix), recomputed[fixed["model"]]), "score shortcut")
        with np.load(path("fit") / (split + ".npz"), allow_pickle=False) as saved:
            require(set(recomputed) == set(saved.files), "candidate missing")
            for name, m in recomputed.items():
                err = float(np.abs(saved[name] - m).max())
                require(err <= 1.0e-8 and (name != fixed["model"] or err == 0), "model drift")
                report.append(dict(split=split, model=name, n=len(m) * 40, max_abs_error=err, exact=err == 0))
    csvout(d / "prediction_replay.csv", report)
    return score, max(r["max_abs_error"] for r in report)


def replay(d):
    index = load(path("decide") / "index.json")
    source = {(r["split"], r["condition"], r["arm"]): r for r in index}
    with (path("evaluate") / "outcomes.csv").open(newline="") as stream:
        counts = {(r["split"], r["condition"], r["arm"]): r for r in csv.DictReader(stream)}
    require(len(source) == len(index) and set(counts) == set(source), "missing arms")
    rows = []
    for split in ("test", "transfer"):
        env = experiment.environment(split)
        truth = cohort.read(split, "oracle")
        for cond, worlds in experiment.CONDITIONS.items():
            for name, cfg, a, _ in experiment.trials(split, cond, env):
                k = split, cond, name
                r = source.pop(k)
                require(all(r[t] == v for t, v in cfg.items()), "changed settings")
                equal(analysis.decisions(r), a)
                x, _, service, clock, submit, _ = experiment.scenario(env, name)
                n = len(x["id"])
                wrong = valid = held = 0
                for i, w in enumerate(worlds):
                    snapshot = cohort.view(service["snapshot"], w)
                    # Construct the target without using the service view function.
                    target = np.stack(
                        [truth["target"][:n, "AB".index(char), :, side] for side, char in enumerate(w)],
                        axis=-1,
                    )
                    require(np.array_equal(target, snapshot), "service and oracle differ")
                    ref = gate.reference(
                        x, clock, snapshot, service["delay"], a["chosen"][i], submit, r["recover"]
                    )
                    require(np.array_equal(ref, a["receipt"][i]), "oracle disagreement")
                    recorded = (ref >= 0).all(-1)
                    correct = (ref == target).all(-1)
                    wrong += int((recorded & ~correct).sum())
                    valid += int((recorded & correct).sum())
                    held += int((~recorded).sum())
                totals = dict(wrong=wrong, valid=valid, held=held, slots=wrong + valid + held)
                require(all(v == int(counts[k][t]) for t, v in totals.items()), "wrong aggregate")
                rows.append(
                    dict(
                        split=split,
                        condition=cond,
                        arm=name,
                        identical_arrays=len(a),
                        scalar_matches=totals["slots"],
                        **totals,
                    )
                )
            print("Replayed full policy and scalar oracle", split, cond, flush=True)
    total = sum(r["slots"] for r in rows)
    require(not source and total == result("decide")["slots"], "incomplete replay")
    csvout(d / "receipt_replay.csv", rows)
    recheck = d / "recheck"
    recheck.mkdir()
    analysis.run(recheck)
    for f in recheck.iterdir():
        require(sha(f) == sha(path("evaluate") / f.name), "resampling drift " + f.name)
    return dict(slots=total, sets=len(rows), same_files=len(list(recheck.iterdir())))


def timing(d, score):
    env = [cohort.partition("train"), cohort.read("train", "service"), cohort.read("train", "clock")]
    rows = []
    for i in range(220):
        x, s, c = [{k: v[i : i + 1] for k, v in obj.items()} for obj in env]
        start = time.perf_counter_ns()
        p = score(x)
        end = time.perf_counter_ns()
        if i >= 20:
            rows.append(dict(batch=i, operation="forecast", replicas=1, ms=(end - start) / 1e6))
        for mode in (
            ("feedback", "status", "adaptive_greedy") if i % 2 else ("adaptive_greedy", "status", "feedback")
        ):
            start = time.perf_counter_ns()
            experiment.dispatch(x, p, s, c, ("AA",), mode)
            elapsed = time.perf_counter_ns() - start
            if i >= 20:
                rows.append(dict(batch=i, operation=mode, replicas=1, ms=elapsed / 1e6))
    summary = []
    for mode in dict.fromkeys(r["operation"] for r in rows):
        a = [r["ms"] for r in rows if r["operation"] == mode]
        summary.append(
            dict(
                operation=mode,
                batches=len(a),
                actions_per_batch=40,
                **{f"p{q}_ms": float(np.percentile(a, q)) for q in (50, 95, 99)},
            )
        )
    csvout(d / "latency.csv", summary)
    csvout(d / "latency_samples.csv", rows)


def run(d):
    for f, h in PINNED.items():
        require(sha(f) == h, "follow-up drift " + f)
        shutil.copyfile(f, d / Path(f).name)
    from . import confirmation

    contracts = tests.regression(d)
    checked = 0
    for split in cohort.SPLITS:
        for kind, bundle in cohort.generate(split).items():
            equal(bundle, cohort.read(split, kind))
            checked += 1
    score, err = rebuild(d)
    print("Cohort and forecast replay passed", checked, err, flush=True)
    replayed = replay(d)
    timing(d, score)
    study = confirmation.run(d / "followup", score)
    require(all(sha(f) == h and sha(d / Path(f).name) == h for f, h in PINNED.items()), "source drift")
    info = dict(
        validated=True,
        replay=replayed,
        contracts=contracts,
        cohort_files=checked,
        max_error=err,
        confirmation=study,
        peak_process_mib=memory_mib(),
    )
    dump(d / "replication.json", info)
    print(info, flush=True)
    return info
