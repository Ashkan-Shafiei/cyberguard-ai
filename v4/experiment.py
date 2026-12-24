"""Run policies with sealed targets. The actuator alone sees the purchased field values."""

import time
import numpy as np
from cyberguard.common import dump, load, sha, require, csvout, memory_mib
from .cohort import read, partition, view
from .pipeline import plan, path, result
from .gate import Desk, execute, Responses
from .policy import before, after, losses, coefficients, best

SECONDARY = (
    "fixed",
    "greedy",
    "additive",
    "risk",
    "cost",
    "degree",
    "disagreement",
    "random",
    "independent",
    "rule",
    "perfect_service",
    "adaptive_greedy",
)
MAIN = ("feedback", "status", "swap")
CONDITIONS = {"coupled": ("AA", "BB"), "crossed": ("AB", "BA")}


def subset(x, n):
    return {k: v[:n] for k, v in x.items()}


def saved_scores(split):
    d = path("fit")
    require(result("fit")["frozen"] == sha(d / "frozen.json"), "configuration changed")
    with np.load(d / (split + ".npz"), allow_pickle=False) as scores:
        return scores[load(d / "frozen.json")["model"]]


def dispatch(
    x, p, service, clock, worlds, mode="feedback", k=4, mask=0.0, recover=True, submit=None, risk=None
):
    """Two separate service instances. No cross-world information except a swap of final choices."""
    desks = [Desk(x, view(service["snapshot"], w), service["delay"], k) for w in worlds]
    start = time.perf_counter()
    init = "feedback" if mode == "swap" else "greedy" if mode == "adaptive_greedy" else mode
    first, initial = before(x, p, k, init, submit, risk)
    responses = [q.read(first) for q in desks]
    chosen = []
    for resp in responses:
        if mode in ("status", "independent"):
            resp = Responses(resp.read, resp.valid, np.zeros_like(resp.changed))
        if mode == "adaptive_greedy":
            weight = coefficients(x["source"], losses(x, p, resp))
            c = first
            for count in range(k // 2 + 1, k + 1):
                c = best(weight, count, include=c)
        else:
            c = after(x, p, first, initial, resp, init, mask, submit)
        chosen.append(c)
    if mode == "swap":
        chosen.reverse()
    trials = []
    for reader, final in zip(desks, chosen, strict=True):
        reader.read(final & ~first)
        buy = reader.seal()
        trial = execute(x, buy, clock, submit=submit, recover=recover)
        trial["moved"] = (final & ~initial).sum(1)
        trials.append(trial)
    out = {key: np.stack([r[key] for r in trials]) for key in trials[0]}
    duration = time.perf_counter() - start
    require((out["chosen"].sum(-1) == k).all() and (out["first"].sum(-1) == k // 2).all(), "cost")
    require(not (out["first"] & ~out["chosen"]).any(), "replacement")
    return out, duration


def settings(split, condition):
    for mode in MAIN:
        yield mode, mode, 4, 0.0, True
    if condition == "crossed":
        return
    for mode in SECONDARY:
        yield mode, mode, 4, 0.0, True
    for k in plan()["budgets"] + [12]:
        if k == 4:
            continue
        for mode in ("feedback", "status"):
            yield f"{mode}_k{k}", mode, k, 0.0, True
    for m in plan()["mask"][1:]:
        yield f"masked_{int(m * 100)}", "feedback", 4, m, True
    for mode in ("feedback", "status"):
        yield mode + "_no_rebind", mode, 4, 0.0, False
        yield mode + "_outage", mode, 4, 0.0, True
    if split == "test" and result("actors")["usable"]:
        for mode in ("judge", "feedback", "status", "random"):
            yield "actor_" + mode, mode, 4, 0.0, True


def environment(split):
    return partition(split), saved_scores(split), read(split, "service"), read(split, "clock")


def scenario(env, name):
    x, p, service, clock = env
    submit = risk = None
    if name.startswith("actor_"):
        n = plan()["llm_groups"]
        x, p, service, clock = subset(x, n), p[:n], subset(service, n), subset(clock, n)
        with np.load(path("actors") / "outputs.npz", allow_pickle=False) as outcomes:
            submit = outcomes["submit"]
            risk = np.nan_to_num(outcomes["risk"], nan=1.0)
    if name.endswith("_outage"):
        # Fixed loss of one random source in each namespace, invisible before a query.
        delay = service["delay"].copy()
        for start in (0, 6):
            failed = start + x["tie"][:, start : start + 6].argmin(1)
            delay[np.arange(len(x["id"])), failed] = 5
        service = dict(service, delay=delay)
    return x, p, service, clock, submit, risk


def trials(split, condition, env):
    for name, mode, k, m, recover in settings(split, condition):
        x, p, service, clock, submit, risk = scenario(env, name)
        out, elapsed = dispatch(
            x, p, service, clock, CONDITIONS[condition], mode, k, m, recover, submit, risk
        )
        yield name, dict(mode=mode, k=k, mask=m, recover=recover), out, elapsed


def preflight():
    from .analysis import safety, summaries, contrasts

    n = 8
    pre = subset(partition("train"), n)
    clock = subset(read("train", "clock"), n)
    svc = subset(read("train", "service"), n)
    truth = subset(read("train", "oracle"), n)
    prob = np.random.default_rng(413).dirichlet(np.ones(4), size=pre["role"].shape)
    for k in (0, 1, 4, 12):
        for method in MAIN:
            out, _ = dispatch(pre, prob, svc, clock, CONDITIONS["coupled"], method, k)
            states = safety(pre, clock, truth, "coupled", out)
            row, _, g = summaries({"arm": method}, out, *states, pre, clock, truth)
            require(row["paid_reads"] == 2 * n * k and len(g["wrong"]) == n, "audit denominator")
    c = contrasts({"positive": np.full(8, 0.025), "zero": np.zeros(8)}, 556, "fixture")
    require(c[0]["low"] == 2.5 and c[1]["p"] == 1, "contrast fixture")


def run(d):
    preflight()
    records = []
    timing = []
    for split in ("test", "transfer"):
        env = environment(split)
        for condition in CONDITIONS:
            for name, settings_, out, elapsed in trials(split, condition, env):
                f = d / f"{split}_{condition}_{name}.npz"
                np.savez_compressed(f, **out)
                records.append(
                    dict(
                        split=split,
                        condition=condition,
                        arm=name,
                        **settings_,
                        file=f.name,
                        replicas=2,
                        groups=out["chosen"].shape[1],
                        sha256=sha(f),
                    )
                )
                timing.append(
                    dict(
                        split=split,
                        condition=condition,
                        arm=name,
                        batch_pairs=out["chosen"].shape[1],
                        elapsed_s=elapsed,
                    )
                )
            print("Sealed", split, condition, len(records), flush=True)
    dump(d / "index.json", records)
    csvout(d / "timing.csv", timing)
    return dict(
        validated=True,
        sets=len(records),
        index_sha256=sha(d / "index.json"),
        peak_process_mib=memory_mib(),
        slots=sum(r["groups"] * 2 * 40 for r in records),
    )
