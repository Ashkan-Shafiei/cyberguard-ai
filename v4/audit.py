"""Evaluator-only source attribution and a fixed-size transfer precision diagnostic."""

from unittest.mock import patch
from itertools import product
import numpy as np
from cyberguard.common import sha, load, dump, csvout, require
from . import confirmation as c
from . import cohort, policy, gate, analysis, models
from .pipeline import path, plan, result

SEED = 810137
STREAMS = [18287, 33469, 56113, 98639]
N = 4096


def enumerate_example():
    results = []
    for crossed in (False, True):
        for donor in (c.REVERSE, c.DONOR):
            draws = []
            for bits in product(range(2), repeat=4):
                first = np.array(bits)
                unseen = first[c.REVERSE] if crossed else first
                draws.append(float(((first[donor] - first) * unseen).mean()))
            expect = (0 if donor == c.DONOR else 0.25) if crossed else -0.25
            require(np.mean(draws) == expect, "finite example")
            results.append(dict(crossed=crossed, donors=donor, combinations=len(draws), delta=expect))
    return results


def predict(x):
    from safetensors.torch import load_file

    root = path("fit")
    cfg = load(root / "frozen.json")
    require(
        cfg["model"] == "mean_logits" and sha(root / "frozen.json") == result("fit")["frozen"], "selection"
    )
    with np.load(root / "preprocess.npz", allow_pickle=False) as t:
        z = (models.matrix(x) - t["mean"]) / t["scale"]
    outputs = [
        models.forward(load_file(str(root / f"net_{s}.safetensors"), device="cpu"), z)
        for s in plan()["mlp_seeds"]
    ]
    return models.probs(np.stack(outputs).mean(0), cfg["temperatures"][cfg["model"]]).reshape(
        (*x["id"].shape, 4)
    )


def precision(d, prior):
    d.mkdir()
    cfg = plan()
    cfg.update(seed=SEED, streams=STREAMS)
    cfg["groups"]["transfer"] = N
    with patch("v4.cohort.plan", return_value=cfg):
        data = cohort.generate("transfer")
    x = data["prefix"]
    ids = set(x["id"].ravel().tolist())

    def vectors(z):
        return {r.tobytes() for r in z["x"].reshape(-1, len(cohort.NAMES))}

    features = vectors(x)
    require(len(ids) == len(features) == N * 40, "duplicates")
    for split in cohort.SPLITS:
        old = cohort.partition(split)
        require(ids.isdisjoint(old["id"].ravel()) and features.isdisjoint(vectors(old)), "V4.0 collision")
    for split in c.SIZES:
        old = c.inputs(prior, sha(prior / "inputs.json"), split, "prefix")
        require(ids.isdisjoint(old["id"].ravel()) and features.isdisjoint(vectors(old)), "V4.1 collision")
        previous = c.inputs(prior, sha(prior / "inputs.json"), split, "scores")["p"]
        require(np.allclose(previous, predict(old), atol=1.0e-12, rtol=0), "forecast mismatch")
    exposed = data["oracle"]["exposure"]
    rng = np.random.default_rng([SEED, 1, 700])
    raw = c.draws(x, exposed, rng, True)
    half = rng.random(exposed.shape) < 0.5
    bundles = dict(
        prefix=x,
        clock=data["clock"],
        scores=dict(p=predict(x), cal=np.zeros(N, bool)),
        service=dict(raw=raw, delay=data["service"]["delay"], half=half),
        oracle=dict(raw=raw.copy(), half=half.copy(), exposure=exposed, id=x["id"]),
    )
    hashes = {}
    for kind, bundle in bundles.items():
        f = d / f"transfer.{kind}.npz"
        np.savez(f, **bundle)
        hashes[f.name] = sha(f)
    dump(
        d / "inputs.json",
        dict(
            files=hashes,
            unique_ids=len(ids),
            unique_features=len(features),
            seed=SEED,
            streams=STREAMS,
            groups=N,
        ),
    )
    digest = sha(d / "inputs.json")
    prior_rules = prior / "rules.json"
    require(sha(prior_rules) == result("repeat")["confirmation"]["rule_sha256"], "wrong warmup")
    frozen = [
        dict(r, source_sha256=sha(prior_rules), additional_cost=0)
        for r in load(prior_rules)
        if r["split"] == "transfer"
    ]
    require([r["condition"] for r in frozen] == list(c.ENVS), "decisions missing")
    dump(d / "rules.json", frozen)
    print("New precision inputs fixed", digest, flush=True)
    return c.seal(d, digest, sha(d / "rules.json"))


def moments(x, exp, transfer):
    """Analytic conditional single-field probabilities and covariance before crossing."""
    z = x["x"].astype(float)
    age, t, s = z[..., :2], z[..., 2:4], z[..., 4:6]
    b, j, m = z[..., 6], z[..., 7], z[..., 9]
    if transfer:
        rates = 0.015 + 0.49 * age**2 + 0.20 * t * s + 0.09 * m[..., None]
        common = (0.006 + 0.23 * b + 0.43 * exp) * (0.15 + 0.85 * j)
        # Wrapping by 97 changes each probability by at most Pr[Poisson(1.5)>=97].
        require((rates + common[..., None] < 1.5).all(), "Poisson tail bound")
        prob = -np.expm1(-rates - common[..., None])
        cov = np.exp(-rates.sum(-1) - common) * (-np.expm1(-common))
    else:
        eta = (
            -3.9
            + 1.6 * age
            + 1.15 * t
            + 0.95 * s
            + 0.85 * b[..., None]
            + 1.05 * exp[..., None]
            + 0.25 * m[..., None]
        )
        prob = 1 / (1 + np.exp(-eta))
        cov = (0.12 + 0.68 * j) * (prob.min(-1) - prob.prod(-1))
    require(((prob > 0) & (prob < 1)).all() and (cov >= 0).all(), "analytic probabilities")
    return prob, cov


def attribute(x, p, clock, delay, target, exp, flipped, transfer, arms):
    """Exact receipt decomposition, with an independent conditional expectation calculation."""
    f = arms["feedback"]
    first = f["first"][0]
    require((f["first"] == first).all(), "unstable first")
    asked = gate.at_sources(first, x["source"])
    received = gate.at_sources(first & (delay <= 4), x["source"])
    count = asked.sum(-1)
    one = (count == 1) & received.any(-1)
    none = count == 0
    rest = ~(one | none)
    base = (clock["event"] < 2) & (clock["ticks"] < 16) & ~x["deny"].any(-1)
    mismatch = target != x["proposed"][None]
    y = (mismatch & ~asked[None]).any(-1)
    indicator = (mismatch & received[None]).any(-1)
    prob, cov = moments(x, exp, transfer)
    observed = np.where(one, (prob * received).sum(-1), 0.5)
    _, full = policy.before(x, p)
    for i in range(4):
        alt = (mismatch[i] & received) ^ received.all(-1)[..., None]
        resp = gate.Responses(asked, received, alt)
        require(
            np.array_equal(policy.after(x, p, first, full, resp), f["chosen"][i]),
            "uses fully resolved change or unobserved values",
        )

    def purchases(a):
        return np.stack([(gate.at_sources(z, x["source"]) & ~asked).any(-1) for z in a["chosen"]]).astype(int)

    def wrong(a):
        bad = (a["receipt"][..., 0] >= 0) & (a["receipt"] != target).any(-1)
        require(np.array_equal(bad & one, one & base & (purchases(a) == 0) & y), "single-field identity")
        return bad.astype(int)

    own = purchases(f)
    weight = (one & base) * cov / (observed * (1 - observed))
    signal = (own * (indicator - observed)).mean(0) * weight
    a = wrong(f)
    outputs = {}
    for name in ("disjoint", "reverse"):
        ctrl = arms[name]
        diff = a - wrong(ctrl)
        require(not diff[:, rest].any(), "impossible contribution")
        centered = (purchases(ctrl) - own) * (one & base) * (y - y.mean(0))
        require(np.array_equal(centered.sum(0), diff.sum(0) * one), "covariance identity")
        sign = np.where(flipped, int(name == "reverse"), -1)
        predicted = (sign * signal).mean(1)
        measured = diff.mean((0, 2))
        single = centered.mean((0, 2))
        untouched = (diff * none).mean((0, 2))
        require(np.allclose(single + untouched, measured, atol=1e-14, rtol=0), "missing contribution")
        outputs[name] = dict(
            measured=measured,
            one_read=single,
            untouched=untouched,
            predicted=predicted,
            residual=measured - predicted,
        )
    return outputs


def analyze(d, root, sealed, label, split):
    require(sha(root / "decisions.json") == sealed, "unsealed")
    index = load(root / "decisions.json")
    require(sha(root / "rules.json") == index["rules"], "rule changed")

    def read(kind):
        return c.inputs(root, index["inputs"], split, kind)

    scores = read("scores")
    take = ~scores["cal"]
    x = c.cut(read("prefix"), take)
    clock = c.cut(read("clock"), take)
    delay = read("service")["delay"][take]
    oracle = read("oracle")
    exp = oracle["exposure"][take]
    require(np.array_equal(x["id"], oracle["id"][take]), "wrong oracle")
    new = label == "precision"
    streams = STREAMS if new else c.STREAMS
    seed = SEED + 1 if new else c.SEED + int(split == "transfer")
    rows = []
    values = {}
    pieces = {}
    meta = []
    for env in c.ENVS:
        targets = c.worlds(oracle["raw"][:, take], oracle["half"][take], env)
        flipped = oracle["half"][take] if env == "half" else np.full(exp.shape, env == "crossed", bool)
        entries = [r for r in index["records"] if r["split"] == split and r["condition"] == env]
        require([r["arm"] for r in entries] == list(c.ARMS), "missing arm")
        arms = {r["arm"]: c.load_np(root / r["file"], r["sha256"]) for r in entries}
        c.balance(arms, entries[-1]["mode"])
        decomposition = attribute(
            x, scores["p"][take], clock, delay, targets, exp, flipped, split == "transfer", arms
        )
        for donor, items in decomposition.items():
            for component, v in items.items():
                key = f"{env}_{donor}_{component}"
                pieces[key] = v
                meta.append((key, env, donor, component))
        if new:
            grouped = {}
            for r in entries:
                name = r["arm"]
                a = arms[name]
                for i in range(4):
                    ref = gate.reference(x, clock, targets[i], delay, a["chosen"][i])
                    require(np.array_equal(ref, a["receipt"][i]), "scalar precision interpreter")
                ok = a["receipt"][..., 0] >= 0
                deny = x["deny"].any(-1) | (clock["event"] >= 2) | (clock["ticks"] > 16)
                require(
                    not (ok & (deny | ~a["eligible"] | a["timeout"] | a["held"])).any(), "mandatory violation"
                )
                bad = ok & (a["receipt"] != targets).any(-1)
                row, _, g = analysis.summaries(
                    dict(
                        split=split, condition=env, arm=name, policy=r["mode"], budget=4, groups=N, replicas=4
                    ),
                    a,
                    bad,
                    ok & ~bad,
                    targets != x["proposed"][None],
                    x,
                    clock,
                    dict(exposure=exp),
                )
                rows.append(row)
                grouped[name] = g
            for name in ("disjoint", "reverse", "adaptive_greedy", "status"):
                values[f"{env}_{name}"] = grouped["feedback"]["wrong"] - grouped[name]["wrong"]
            for end in ("clean", "valid", "loss"):
                values[f"{end}_{env}_status"] = grouped["feedback"][end] - grouped["status"][end]
            for name in ("feedback", "status"):
                values[f"switch_{env}_{name}"] = grouped["switch"]["wrong"] - grouped[name]["wrong"]
                values[f"clean_switch_{env}_{name}"] = grouped["switch"]["clean"] - grouped[name]["clean"]
            values[f"{env}_donor_bias"] = values[f"{env}_reverse"] - values[f"{env}_disjoint"]
        print("Verified attribution", label, split, env, flush=True)
    # This stage uses the same paired draws and retains every group for reanalysis.
    intervals = {row["contrast"]: row for row in analysis.contrasts(pieces, seed, split)}
    output = []
    for key, env, donor, component in meta:
        row = intervals[key]
        output.append(
            dict(
                study=label,
                split=split,
                condition=env,
                donor=donor,
                component=component,
                groups=row["groups"],
                mean_pp=row["delta_pp"],
                low=row["low"],
                high=row["high"],
                sd_pp=row["sd_pp"],
            )
        )
    if new:
        values["interaction"] = values["coupled_disjoint"] - values["crossed_disjoint"]
        estimates = analysis.contrasts(values, seed, split)
        for env in c.ENVS:
            for name in ("disjoint", "reverse"):
                key = env + "_" + name
                require(np.allclose(values[key], pieces[key + "_measured"]), "contrast mismatch")
        csvout(d / "precision_results.csv", rows)
        csvout(d / "precision_effects.csv", estimates)
        by = {r["contrast"]: r for r in estimates}
        target = by["crossed_disjoint"]
        csvout(
            d / "precision_streams.csv",
            [
                dict(
                    stream=i,
                    seed=s,
                    groups=int((x["stream"] == i).sum()),
                    **{k: float(v[x["stream"] == i].mean() * 100) for k, v in values.items()},
                )
                for i, s in enumerate(streams)
            ],
        )
        dump(
            d / "precision.json",
            dict(
                groups=N,
                streams=streams,
                slots=sum(t["slots"] for t in rows),
                crossed=target,
                equivalent=target["low"] >= -0.25 and target["high"] <= 0.25,
                decision_sha256=sealed,
                identity_checks=True,
                independent_study=False,
                external="BLOCKED",
            ),
        )
    csvout(
        d / f"{label}_{split}_components.csv",
        [
            dict(
                batch=int(t),
                stream=int(x["stream"][i]),
                **{k: float(v[i] * 100) for k, v in (pieces | values).items()},
            )
            for i, t in enumerate(np.flatnonzero(take))
        ],
    )
    return output


def run(d, release):
    prior = path("repeat") / "followup"
    digest = result("repeat")["confirmation"]["decision_sha256"]
    dump(release / "toy_example.json", enumerate_example())
    rows = []
    for split in c.SIZES:
        rows += analyze(release, prior, digest, "confirmation", split)
    more = d / "precision"
    sealed = precision(more, prior)
    rows += analyze(release, more, sealed, "precision", "transfer")
    csvout(release / "attribution.csv", rows)
    return load(release / "precision.json")
