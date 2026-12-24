"""Source selection using only prefix posteriors, query success and paid change indicators."""

from functools import lru_cache
from itertools import combinations
import numpy as np
from cyberguard.common import require
from .gate import at_sources


@lru_cache(maxsize=24)
def sets_of(k):
    m = np.asarray(list(combinations(range(12), k)), int)
    z = np.zeros((len(m), 12), bool)
    z[np.arange(len(m))[:, None], m] = True
    basis = np.concatenate([z, (z[:, :6, None] & z[:, None, 6:]).reshape(len(m), 36)], axis=1).astype(float)
    z.setflags(write=False)
    basis.setflags(write=False)
    return z, basis


def coefficients(edges, loss):
    """Expand four expected losses exactly as linear gains plus signed bipartite interactions."""
    base, a, b, pair = loss.transpose(2, 0, 1)
    g = len(base)
    flat = np.arange(g)[:, None] * 48
    left = edges[..., 0]
    right = edges[..., 1]
    require((left < 6).all() and (left >= 0).all() and (right >= 6).all() and (right < 12).all(), "graph")
    f = np.zeros(g * 48)
    np.add.at(f, flat + left, base - a)
    np.add.at(f, flat + right, base - b)
    np.add.at(f, flat + 12 + left * 6 + (right - 6), a + b - base - pair)
    return f.reshape(g, 48)


def best(coef, k, include=None, subset=None, universe=None):
    if universe is None:
        slots, features = sets_of(k)
    else:
        slots, features = universe
    score = coef @ features.T
    if include is not None:
        score[include.astype(float) @ (~slots).astype(float).T > 0] = -np.inf
    if subset is not None:
        score[(~subset).astype(float) @ slots.astype(float).T > 0] = -np.inf
    winner = score.argmax(1)
    require(np.isfinite(score[np.arange(len(score)), winner]).all(), "infeasible")
    return slots[winner]


def losses(x, p, feedback=None, method="feedback", mask=0.0, submit=None, risk=None):
    """Index order is none, left, right, both. A miss on a requested source forces a hold."""
    require(
        p.shape == x["id"].shape + (4,)
        and np.allclose(p.sum(-1), 1)
        and np.isfinite(p).all()
        and (p >= 0).all(),
        "forecasts",
    )
    l = p[..., 1] + p[..., 3]
    r = p[..., 2] + p[..., 3]
    q = 1 - p[..., 0]
    if method == "independent":
        q = 1 - (1 - l) * (1 - r)
    active = ~x["deny"].any(-1)
    if submit is not None:
        active &= submit
    if method in ("risk", "cost", "degree", "disagreement", "judge"):
        if method == "cost":
            q = q * x["severity"]
        if method == "degree":
            q = np.ones_like(q)
        if method == "disagreement":
            q = q + 0.5 * np.abs(l - r)
        if method == "judge":
            q = risk
        z = np.zeros_like(q)
        return np.stack([q, z, z, z], axis=-1) * active[..., None]
    rl, rr = at_sources(x["availability"], x["source"]).transpose(2, 0, 1)
    if method == "perfect_service":
        rl, rr = np.ones_like(l), np.ones_like(r)
    if feedback is not None:
        active &= ~(feedback.read & ~feedback.valid).any(-1)
        left, right = feedback.valid.transpose(2, 0, 1)
        rl = np.where(left, 1, rl)
        rr = np.where(right, 1, rr)
        if method not in ("status", "independent"):
            # Learn about the *unread* field using the change of a field already repaired.
            changed_l, changed_r = feedback.changed.transpose(2, 0, 1)
            rem_r = np.where(changed_l, p[..., 3], p[..., 2]) / np.clip(
                np.where(changed_l, l, 1 - l), 1e-10, 1
            )
            rem_l = np.where(changed_r, p[..., 3], p[..., 1]) / np.clip(
                np.where(changed_r, r, 1 - r), 1e-10, 1
            )
            if method == "rule":
                rem_r = changed_l.astype(float)
                rem_l = changed_r.astype(float)
            r = np.where(left & (x["missing"][..., 0] >= mask), rem_r, r)
            l = np.where(right & (x["missing"][..., 1] >= mask), rem_l, l)
    return (
        np.stack([q, rl * r + 0.5 * (1 - rl), rr * l + 0.5 * (1 - rr), 0.5 * (1 - rl * rr)], axis=-1)
        * active[..., None]
    )


def before(x, p, k=4, method="feedback", submit=None, risk=None):
    require(
        0 <= k <= 12
        and method
        in (
            "feedback",
            "status",
            "fixed",
            "independent",
            "rule",
            "perfect_service",
            "greedy",
            "additive",
            "risk",
            "degree",
            "disagreement",
            "cost",
            "random",
            "judge",
        ),
        "method",
    )
    cost = losses(x, p, method=method, submit=submit, risk=risk)
    w = coefficients(x["source"], cost)
    if method == "random":
        w[:, :12] = x["tie"]
        w[:, 12:] = 0
    if method == "additive":
        w[:, 12:] = 0
    if method == "greedy":
        prev = np.zeros((len(w), 12), bool)
        for t in range(k):
            prev = best(w, t + 1, include=prev)
        final = prev
    else:
        final = best(w, k)
    first = best(w, k // 2, subset=final)
    return first, final


def after(x, p, first, initial, response, method="feedback", mask=0.0, submit=None):
    k = int(initial[0].sum())
    require((initial.sum(1) == k).all() and not (first & ~initial).any(), "budget")
    if method in ("feedback", "status", "rule", "independent", "perfect_service"):
        require(np.array_equal(response.read, at_sources(first, x["source"])), "wrong information set")
        w = coefficients(x["source"], losses(x, p, response, method, mask, submit))
        return best(w, k, include=first)
    return initial
