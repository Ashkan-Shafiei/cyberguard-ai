"""Metered action selection with lagged evidence and fixed, version-bound receipts."""

import numpy as np
from .common import read, arrays, path, load, csvout, dump, sha, require
from .gate import Desk, execute
from .policy import before, after, losses, coefficients, best

ARMS = ("status", "feedback", "attenuated", "switch", "adaptive", "greedy")
SCENARIOS = ("test", "transfer", "drift", "shift")
T = 96


def mask(split, n):
    if split in ("test", "transfer"):
        return np.zeros((n, 40), bool)
    require(n == 32 * T, "trajectory length")
    phase = (np.arange(n) % T // 24)[:, None]
    return (phase == 1) | (
        (phase == 3) & (np.random.default_rng(907 + SCENARIOS.index(split)).random((n, 40)) < 0.5)
    )


def world(store, crossed):
    own = store[:, 0].copy()
    own[:, :, 1] = np.where(crossed, store[:, 1, :, 1], own[:, :, 1])
    return own


def shrink(p, uncertainty, active):
    # Preserve both marginals. Only shrink the dependency of a remaining field on a paid read.
    l, r = p[..., 1] + p[..., 3], p[..., 2] + p[..., 3]
    independent = np.stack([(1 - l) * (1 - r), l * (1 - r), (1 - l) * r, l * r], -1)
    mix = active / (1 + (uncertainty / 0.05) ** 2)
    return p * mix[..., None] + independent * (1 - mix[..., None])


def available(history, n):
    if len(history) < 8:
        return np.zeros(n, bool)
    window = np.stack(history[-16:])
    return window.mean(0) > 1.96 * window.std(0, ddof=1) / np.sqrt(len(window))


def observe(p, answer, deny):
    valid = answer.valid.all(-1) & ~deny.any(-1)
    a, b = answer.changed.transpose(2, 0, 1)
    l, r = p[..., 1] + p[..., 3], p[..., 2] + p[..., 3]
    lr = np.where(b, p[..., 3], p[..., 1]) / np.where(b, r, 1 - r).clip(1e-10)
    rl = np.where(a, p[..., 3], p[..., 2]) / np.where(a, l, 1 - l).clip(1e-10)
    gain = ((l - a) ** 2 + (r - b) ** 2 - (lr - a) ** 2 - (rl - b) ** 2) / 2
    return (valid * gain).mean(1), valid.sum(1)


def step(x, p, spread, clock, values, delay, method, hist):
    n = len(p)
    use = available(hist, n) if method in ("switch", "adaptive") else np.full(n, method != "status")
    first, initial = before(x, p, method="greedy" if method == "greedy" else "feedback")
    desk = Desk(x, values, delay, 4)
    seen = desk.read(first)
    if method == "greedy":
        w = coefficients(x["source"], losses(x, p, seen))
        chosen = best(w, 4, include=best(w, 3, include=first))
    else:
        adjusted = p
        if method in ("adaptive", "attenuated"):
            adjusted = np.where(seen.valid.any(-1)[..., None], shrink(p, spread, 1.0), p)
        if use.any():
            chosen = after(x, adjusted, first, initial, seen)
        if not use.all():
            fallback = after(x, p, first, initial, seen, "status")
            chosen = np.where(use[:, None], chosen, fallback) if use.any() else fallback
    answer = desk.read(chosen & ~first)
    buy = desk.seal()
    effect = execute(x, buy, clock)
    gain, count = observe(p, answer, x["deny"])
    hist.append(gain)
    require((chosen.sum(1) == 4).all() and (first.sum(1) == 2).all() and not (first & ~chosen).any(), "calls")
    return dict(
        receipt=effect["receipt"],
        first=first,
        chosen=chosen,
        attempts=buy["attempts"],
        returned=buy["returned"],
        gain=gain,
        pairs=count,
        uses=use,
    )


def simulate(x, p, spread, clock, snapshot, delay, method, stream):
    if not stream:
        return step(x, p, spread, clock, snapshot, delay, method, [])
    history = []
    records = []
    for t in range(T):
        ix = slice(t, None, T)
        obs = {k: v[ix] for k, v in x.items()}
        tick = {k: v[ix] for k, v in clock.items()}
        records.append(step(obs, p[ix], spread[ix], tick, snapshot[ix], delay[ix], method, history))
    return {
        k: np.stack([r[k] for r in records], 1).reshape(len(p), *records[0][k].shape[1:]) for k in records[0]
    }


def run(d):
    root = path("freeze")
    winner = load(root / "frozen.json")["winner"]["model"]
    records = []
    for split in SCENARIOS:
        stream = split in ("drift", "shift")
        x = read(split)
        service = read(split, "service")
        clock = read(split, "clock")
        models = arrays(root / (split + ".npz"))
        p = models[winner]
        snap = world(service["snapshot"], mask(split, len(p)))
        initial = None
        for arm in ARMS:
            if not stream and arm in ("switch", "adaptive"):
                continue
            result = simulate(x, p, models["uncertainty"], clock, snap, service["delay"], arm, stream)
            if initial is None:
                initial = result["first"]
            if arm != "greedy":
                require(np.array_equal(initial, result["first"]), "mismatched initial calls")
            f = d / f"{split}_{arm}.npz"
            np.savez_compressed(f, **result)
            records.append(dict(split=split, arm=arm, file=f.name, sha256=sha(f)))
        print("Sealed", split, flush=True)
    dump(d / "index.json", records)
    csvout(d / "decisions.csv", records)
    return dict(validated=True, sets=len(records), winner=winner)
