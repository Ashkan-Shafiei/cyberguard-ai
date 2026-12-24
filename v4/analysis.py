"""Prespecified paired batch inference. The first job allowed to open test targets."""

import numpy as np
from cyberguard.common import csvout, dump, require, load, sha, memory_mib
from .cohort import read, view, partition
from .experiment import CONDITIONS, SECONDARY, MAIN
from .pipeline import path, plan, result


def empirical(mask, den):
    return float((mask & den).sum() / den.sum()) if den.any() else None


def safety(x, clock, truth, cond, a):
    target = np.stack([view(truth["target"], w) for w in CONDITIONS[cond]])
    require(np.array_equal(x["id"], truth["id"]), "wrong ground truth")
    initial = x["proposed"][None] != target
    effect = a["receipt"]
    require(effect.shape == target.shape and ((effect >= -1) & (effect < 97)).all(), "malformed state")
    exists = effect[..., 0] != -1
    require(np.array_equal(exists, effect[..., 1] != -1), "partial receipt")
    require(
        not (
            exists
            & (
                ~a["eligible"]
                | a["held"]
                | a["timeout"]
                | (clock["event"] >= 2)[None]
                | (clock["ticks"] > 16)[None]
                | x["deny"].any(-1)[None]
            )
        ).any(),
        "mandatory bypass",
    )
    bad = exists & (effect != target).any(-1)
    good = exists & ~bad
    require(not (bad & ~initial.any(-1)).any(), "new mismatch after a trusted update")
    require((bad.astype(int) + good + ~exists == 1).all(), "outcome partition")
    return bad, good, initial


def summaries(tag, a, bad, good, initial, x, clock, truth):
    exposure = np.broadcast_to(truth["exposure"], bad.shape)
    base = initial.any(-1)
    stale = a["restorable"]
    written = bad | good
    pair = initial.all(-1)
    clean = ~exposure
    n = bad.size
    require(exposure.sum() == clean.sum(), "denominator")
    row = dict(
        **tag,
        slots=n,
        exposed=int(exposure.sum()),
        wrong=int(bad.sum()),
        valid=int(good.sum()),
        held=int((~written).sum()),
        wrong_rate=float(bad.mean()),
        valid_rate=float(good.mean()),
        hold_rate=float((~written).mean()),
        exposed_wrong=empirical(bad, exposure),
        clean_valid=empirical(good, clean),
        exposed_valid=empirical(good, exposure),
        paid_reads=int(a["chosen"].sum()),
        requested_fields=int(a["attempts"].sum()),
        returned_fields=int(a["returned"].sum()),
        fields_per_batch=float(a["attempts"].mean()),
        service_failures=int(a["failures"].sum()),
        read_holds=int(a["held"].sum()),
        gate_timeouts=int(a["timeout"].sum()),
        authorized_retries=int(a["recovered"].sum()),
        correct_retries=int((good & a["recovered"]).sum()),
        wrong_retries=int((bad & a["recovered"]).sum()),
        recovery=empirical(a["recovered"], stale),
        mean_read_ticks=float(a["delay"].mean()),
        original_mismatches=int(base.sum()),
        original_double=int(pair.sum()),
        repaired=int((base & good).sum()),
        repair_rate=empirical(good, base),
        wrong_given_written=empirical(bad, written),
        safe_unfinished=empirical(~written, ~base),
        missed=empirical(bad, base),
        weighted_wrong=float((bad * x["severity"][None]).mean()),
        loss=float((bad + 0.5 * ~written).mean()),
        second_changed=float((a["moved"] > 0).mean()),
        missing=0,
        bypasses=0,
    )
    slices = []
    if tag["arm"] in MAIN:
        for field, v in [
            ("role", x["role"]),
            ("domain", np.broadcast_to(x["domain"][:, None], x["role"].shape)),
            ("lineage", x["x"][..., 7].astype(int)),
            ("event", clock["event"]),
            ("errors", initial.sum(-1)),
            ("paid_wait", np.broadcast_to(a["delay"][..., None], bad.shape)),
        ]:
            for level in np.unique(v):
                sub = np.broadcast_to(v == level, bad.shape)
                slices.append(
                    dict(
                        **tag,
                        field=field,
                        level=int(level),
                        n=int(sub.sum()),
                        wrong=empirical(bad, sub),
                        valid=empirical(good, sub),
                    )
                )
    groups = dict(
        wrong=bad.mean((0, 2)),
        valid=good.mean((0, 2)),
        clean=(good & clean).mean((0, 2)) * 2,
        weighted=(bad * x["severity"][None]).mean((0, 2)),
        loss=(bad + 0.5 * ~written).mean((0, 2)),
    )
    return row, slices, groups


def differences(coupled, crossed):
    def diffs(g, control, what="wrong"):
        return g["feedback"][what] - g[control][what]

    values = {
        "feedback_status": diffs(coupled, "status"),
        "clean_status": diffs(coupled, "status", "clean"),
        "valid_status": diffs(coupled, "status", "valid"),
        "feedback_swap": diffs(coupled, "swap"),
        "crossed_swap": diffs(crossed, "swap"),
        "interaction": diffs(coupled, "swap") - diffs(crossed, "swap"),
        "crossed_status": diffs(crossed, "status"),
        "loss_status": diffs(coupled, "status", "loss"),
    }
    for name in SECONDARY:
        values["vs_" + name] = diffs(coupled, name)
    return values


def contrasts(values, seed, split):
    """Same paired resample for every control. Preserve shared twins and crossed worlds."""
    rng = np.random.default_rng(seed)
    names = list(values)
    d = np.column_stack(list(values.values())) * 100
    n, p = d.shape
    draws = plan()["permutations"]
    avg = d.mean(0)
    sd = d.std(axis=0, ddof=1)
    boot = np.empty((draws, p))
    extreme = np.zeros(p, int)
    for start in range(0, draws, 200):
        take = min(200, draws - start)
        ids = rng.integers(n, size=(take, n))
        w = np.bincount((ids + np.arange(take)[:, None] * n).ravel(), minlength=take * n).reshape(take, n)
        boot[start : start + take] = (w.astype(float) @ d) / n
        flip = rng.integers(0, 2, size=(take, n), dtype=np.int8) * 2 - 1
        extreme += (np.abs(flip.astype(float) @ d / n) >= np.abs(avg) - 1e-10).sum(0)
    low, high = np.quantile(boot, [0.025, 0.975], axis=0)
    rows = []
    for j, name in enumerate(names):
        rows.append(
            dict(
                split=split,
                contrast=name,
                endpoint="clean valid"
                if name.startswith("clean")
                else "valid"
                if name.startswith("valid")
                else "loss"
                if name.startswith("loss")
                else "wrong",
                groups=n,
                delta_pp=float(avg[j]),
                low=float(low[j]),
                high=float(high[j]),
                sd_pp=float(sd[j]),
                dz=float(avg[j] / sd[j]) if sd[j] > 0 else None,
                p=float((1 + extreme[j]) / (draws + 1)),
                draws=draws,
                holm=None,
            )
        )
    family = sorted([row for row in rows if row["contrast"].startswith("vs_")], key=lambda r: r["p"])
    last = 0.0
    for j, r in enumerate(family):
        last = max(last, min(1.0, (len(family) - j) * r["p"]))
        r["holm"] = last
    return rows


def classifier(split, x, truth):
    from v3.analysis import rates, reliability

    metrics = []
    calibration = []
    current = truth["target"][:, 0] != x["proposed"]
    labels = (current[..., 0].astype(int) + 2 * current[..., 1]).ravel()
    target = labels > 0
    with np.load(path("fit") / (split + ".npz"), allow_pickle=False) as models:
        for name in models.files:
            q = models[name].reshape(-1, 4)
            score = 1 - q[:, 0]
            m = rates(target, score >= 0.5, score)
            rel, bins = reliability(name, score, target.astype(int))
            logloss = float(-np.log(q[np.arange(len(q)), labels].clip(1.0e-12)).mean())
            metrics.append(dict(split=split, model=name, joint_nll=logloss, threshold=0.5, **(m | rel)))
            calibration.extend(dict(split=split, **b) for b in bins)
    return metrics, calibration


def decisions(entry):
    f = path("decide") / entry["file"]
    require(sha(f) == entry["sha256"], "decision drift")
    with np.load(f, allow_pickle=False) as z:
        return dict(z)


def run(d):
    source = path("decide")
    require(sha(source / "index.json") == result("decide")["index_sha256"], "unsealed decisions")
    idx = load(source / "index.json")
    outcomes = []
    slices = []
    rows = []
    streams = []
    models = []
    bins = []
    clusters = []
    checks = []
    for si, split in enumerate(("test", "transfer")):
        x = partition(split)
        truth = read(split, "oracle")
        clock = read(split, "clock")
        mets, cal = classifier(split, x, truth)
        models += mets
        bins += cal
        grouped = {}
        for cond in CONDITIONS:
            grouped[cond] = {}
            arms = {}
            for ent in idx:
                if ent["split"] != split or ent["condition"] != cond:
                    continue
                name = ent["arm"]
                n = ent["groups"]
                a = decisions(ent)
                require(
                    a["chosen"].shape == (2, n, 12) and (a["chosen"].sum(-1) == ent["k"]).all(),
                    "source count",
                )
                obs, tm, gold = [{key: v[:n] for key, v in z.items()} for z in (x, clock, truth)]
                bad, good, initial = safety(obs, tm, gold, cond, a)
                row, sl, g = summaries(
                    dict(split=split, condition=cond, arm=name, budget=ent["k"], groups=n),
                    a,
                    bad,
                    good,
                    initial,
                    obs,
                    tm,
                    gold,
                )
                outcomes.append(row)
                slices += sl
                grouped[cond][name] = g
                if name in MAIN:
                    arms[name] = a
            f, b, s = [arms[k] for k in MAIN]
            require(
                np.array_equal(f["first"], b["first"]) and np.array_equal(f["first"], s["first"]),
                "unmatched first stage",
            )
            require(
                np.array_equal(f["chosen"][::-1], s["chosen"])
                and np.array_equal(b["chosen"][0], b["chosen"][1]),
                "swap or status drift",
            )
            for key in ("attempts", "returned", "failures", "eligible", "timeout", "held", "delay"):
                require(np.array_equal(f[key][::-1], s[key]), "workload imbalance " + key)
            require(np.array_equal(f["receipt"][::-1] >= 0, s["receipt"] >= 0), "unequal dispatch")
            checks.append(
                dict(
                    split=split,
                    condition=cond,
                    exchanged=True,
                    allocation_changed=float((f["chosen"] != b["chosen"]).any(-1).mean()),
                    twin_changed=float((f["chosen"][0] != f["chosen"][1]).any(-1).mean()),
                    paired_actions=int(f["eligible"].size),
                )
            )
        equal = grouped["coupled"]
        for k in ("feedback_k0", "feedback_k1", "feedback_k12"):
            for end in ("wrong", "valid"):
                require(
                    np.array_equal(equal[k][end], equal[k.replace("feedback", "status")][end]),
                    "boundary check",
                )
        require(not equal["feedback_k12"]["wrong"].any(), "full information failed")
        v = differences(equal, grouped["crossed"])
        rows += contrasts(v, plan()["seed"] + si, split)
        for i, stream in enumerate(x["stream"]):
            clusters.append(
                dict(
                    split=split,
                    batch=i,
                    stream=int(stream),
                    **{k: float(val[i] * 100) for k, val in v.items()},
                )
            )
        for st in np.unique(x["stream"]):
            choose = x["stream"] == st
            streams.append(
                dict(
                    split=split,
                    stream=int(st),
                    seed=plan()["streams"][st],
                    groups=int(choose.sum()),
                    **{k: float(val[choose].mean() * 100) for k, val in v.items()},
                )
            )
        print("Analyzed", split, len(x["id"]), "batches", flush=True)
    require(sum(o["slots"] for o in outcomes) == result("decide")["slots"], "missing trial")
    for name, table in (
        ("outcomes", outcomes),
        ("slices", slices),
        ("contrasts", rows),
        ("streams", streams),
        ("classification", models),
        ("calibration_bins", bins),
        ("batch_contrasts", clusters),
        ("workload_checks", checks),
    ):
        csvout(d / (name + ".csv"), table)
    focus = {r["contrast"]: r for r in rows if r["split"] == "test"}
    criteria = dict(
        safety=focus["feedback_status"]["high"] < 0,
        utility=focus["clean_status"]["low"] >= -100 * plan()["margin"],
        exchange=focus["feedback_swap"]["high"] < 0,
        interaction=focus["interaction"]["high"] < 0,
        balanced=len(checks) == 4 and all(o["bypasses"] == o["missing"] == 0 for o in outcomes),
    )
    dump(d / "verdict.json", dict(criteria=criteria, supported=all(criteria.values()), external="BLOCKED"))
    return dict(
        validated=True,
        supported=all(criteria.values()),
        checks=criteria,
        peak_process_mib=memory_mib(),
        outcomes=len(outcomes),
        replicas_slots=sum(o["slots"] for o in outcomes),
    )
