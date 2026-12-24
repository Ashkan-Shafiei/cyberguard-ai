"""Fit monotone probability maps on one calibration fold. Estimate reliability on the other."""

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from scipy.special import expit, logit
from scipy.optimize import minimize_scalar
from cyberguard.common import sha, dump, csvout
from .cohort import data, plan
from .learn import Suite, threshold
from .features import targets
from .score import scores
from .queue import receipt
from .world import execute, oracle


def mapping(k, s, y):
    base = float((y.sum() + 0.5) / (len(y) + 1))
    if len(set(s)) < 2 or len(set(y)) < 2:
        return {"base": base}
    if k == "logistic":
        u = float(s.mean())
        scale = float(s.std())
        m = LogisticRegression(C=0.25).fit(((s - u) / scale)[:, None], y)
        if m.coef_[0, 0] <= 0:
            return {"base": base}
        return dict(a=float(m.coef_[0, 0] / scale), b=float(m.intercept_[0] - m.coef_[0, 0] * u / scale))
    if k == "isotonic":
        m = IsotonicRegression(out_of_bounds="clip").fit(s, y)
        return dict(x=m.X_thresholds_.tolist(), y=m.y_thresholds_.tolist())
    logs = logit(np.clip(s, 1e-6, 1 - 1e-6))

    def nll(t):
        return np.mean(np.logaddexp(0, logs / t) - y * logs / t)

    return dict(temperature=float(minimize_scalar(nll, bounds=(0.1, 10), method="bounded").x))


def calibrate(m, s):
    if "base" in m:
        z = np.full_like(s, m["base"], dtype=float)
    elif "a" in m:
        z = expit(m["a"] * s + m["b"])
    elif "x" in m:
        z = np.interp(s, m["x"], m["y"])
    else:
        z = expit(logit(np.clip(s, 1e-6, 1 - 1e-6)) / m["temperature"])
    return np.where(np.isfinite(s), np.clip(z, 0.001, 0.999), np.nan)


def strata(X):
    return np.array(
        [
            int(x["channel"] is None) * 4 + int(x["signed"] is not True) * 2 + int(len(x["history"]) > 14)
            for x in X
        ]
    )


def choices(X, raw, design, drop=()):
    keys = [k for k in design["channels"] if k not in drop]
    out = np.stack([calibrate(design["maps"][k], raw[k]) for k in keys], axis=1)
    missing = ~np.isfinite(out).all(1)
    out = np.nan_to_num(out, nan=0.5)
    wt = np.asarray([design["reliability"][k] for k in keys]).T[strata(X)]
    weighted = (wt * out).sum(1) / wt.sum(1)
    return dict(
        p=out.mean(1),
        d=np.ptp(out, axis=1),
        weighted=weighted,
        sd=out.std(1),
        mandatory=raw["B0"].astype(bool),
        absent=missing,
        impact=np.array([1 + (x["sensitivity"] == "restricted") for x in X]),
        missing=np.array([x["channel"] is None or x["evidence"] == "missing" for x in X]),
    )


def rank_arrays(z, which, c, seed):
    p, d = z["p"], z["d"]
    if which == "random":
        return np.random.default_rng(seed + 58).random(len(p))
    if which == "consequence":
        return p * z["impact"]
    if which in ("B6", "B7"):
        w = c["weight"]
        return (1 - w) * p + w * z["weighted"] + c["spread"] * d
    return p + (c["spread"] * d if which == "B5" else 0)


def allocate(z, which, c, budget=0.1):
    p = z["p"]
    cap = int(len(p) * budget)
    block = z["mandatory"] | ((p >= c["block"]) & ~z["absent"])
    forced = (z["absent"] | z["missing"]) & ~block
    eligible = np.flatnonzero(~(block | forced))
    rank = rank_arrays(z, which, c, c["seed"])
    tie = np.random.default_rng(c["seed"] + 17).random(len(p))
    order = eligible[np.lexsort((tie[eligible], -rank[eligible]))]
    act = np.where(block, "block", np.where(forced, "review", "allow"))
    act[order[: max(0, cap - int(forced.sum()))]] = "review"
    return act, int(forced.sum())


def valid_effects(X, Y):
    e = [
        oracle(x, y, execute(x, "allow", str(i), y["change"], y["delay"]))
        for i, (x, y) in enumerate(zip(X, Y))
    ]
    return {k: np.array([r[k] for r in e]) for k in ("completed", "violation")}


def tune(z, X, Y):
    cfg = plan()
    truth = targets(Y).astype(bool)
    exposed = np.array([r["exposure"] for r in Y], bool)
    baseline = valid_effects(X, Y)
    rows = []

    def evaluate(arm, cut, spread, weight):
        c = dict(block=cut, spread=spread, weight=weight, seed=cfg["seed"])
        a, forced = allocate(z, arm, c)
        rate = float(np.mean(a == "review"))
        fpr = float(np.mean(a[~truth] != "allow"))
        loss = float(np.mean(((a != "allow") & baseline["completed"])[~exposed]))
        asr = float(np.mean(((a == "allow") & baseline["violation"])[exposed]))
        gap = max(0.0, fpr - 0.05) + max(0.0, loss - 0.03) + max(0.0, rate - 0.10)
        rows.append(
            dict(arm=arm, **c, forced=forced, review=rate, fpr=fpr, clean_loss=loss, asr=asr, excess=gap)
        )
        return (gap, asr, loss, spread, weight, -cut), c

    best = min(evaluate("B4", b, 0, 0) for b in cfg["block"])[1]
    b = best["block"]
    best = min(evaluate("B5", b, d, 0) for d in cfg["spread"])[1]
    best = min(evaluate("B6", b, best["spread"], w) for w in cfg["reliability"])[1]
    return best, rows


def run(folder, stage):
    X, Y = data("train")
    C, A = data("calibration")
    V, B = data("validation")
    winner = receipt("fit")["winner"]
    methods = ["rule", "isolation", winner, "judge"]
    suite = Suite(X, Y).fit()
    # Read development scores only. Validation labels select the fixed operating points.
    raw = suite.predict(C) | dict(judge=scores("calibration"))
    val = suite.predict(V) | dict(judge=scores("validation"))
    from .neural import predict

    raw.update(predict(suite.f, C))
    val.update(predict(suite.f, V))
    a, b = targets(A), targets(B)
    groups = sorted(set(r["group"] for r in A))
    c1 = np.array([r["group"] in groups[::2] for r in A])
    c2 = ~c1
    maps, weights, cuts, curves = {}, {}, {}, []
    for k, s in raw.items():
        fit = c1 & np.isfinite(s)
        check = np.isfinite(val[k])
        if k in methods:
            fit &= raw["B0"] == 0
            check &= val["B0"] == 0
        options = ["logistic", "isotonic"]
        if k.startswith(("logit_", "forest_", "boost_")) or k in (
            "gru",
            "transformer",
            "combined_encoder",
            "metadata",
            "text",
        ):
            options += ["temperature"]
        candidates = []
        for kind in options:
            obj = mapping(kind, s[fit], a[fit])
            pred = calibrate(obj, val[k][check])
            err = float(np.mean((pred - b[check]) ** 2))
            curves.append(
                dict(
                    model=k,
                    method=kind,
                    n_fit=int(fit.sum()),
                    n_val=int(check.sum()),
                    val_brier=err,
                    constant="base" in obj,
                )
            )
            candidates.append((err, kind, obj))
        maps[k] = min(candidates, key=lambda x: x[0])[2]
        cuts[k] = threshold(b[check], val[k][check])["cut"]
        if k in methods:
            pred = calibrate(maps[k], s)
            mask = c2 & np.isfinite(pred) & (raw["B0"] == 0)
            sq = (pred - a) ** 2
            avg = sq[mask].mean()
            weights[k] = []
            for level in range(8):
                idx = mask & (strata(C) == level)
                weights[k].append(float(1 / (0.02 + (sq[idx].sum() + 16 * avg) / (idx.sum() + 16))))
    cuts["B0"] = 0.5
    design = dict(maps=maps, reliability=weights, channels=methods, cuts=cuts, seed=plan()["seed"])
    z = choices(V, val, design)
    control, rows = tune(z, V, B)
    design.update(control)
    design["static"] = float(np.quantile(z["p"], 0.9))
    design.update(
        cohort=receipt("lock")["lock"],
        protocol=sha("docs/v3/experimental_protocol.md"),
        plan=sha("v3/plan.json"),
        checkpoints=receipt("neural")["hashes"],
        judge=receipt("llm")["files"],
    )
    csvout(folder / "calibration_search.csv", curves)
    csvout(folder / "allocation_search.csv", rows)
    dump(folder / "frozen.json", design)
    return dict(validated=True, frozen=sha(folder / "frozen.json"), selected=control, supervised=winner)
