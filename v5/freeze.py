"""Cross-fitted stacking, temperature calibration and validation-only cutoffs."""

import numpy as np
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from .common import path, require, csvout, dump, labels, SPLITS

TEMPS = (0.6, 0.75, 0.9, 1.0, 1.1, 1.3, 1.5, 2.0, 2.5, 3.0)


def tune_thresholds(y, risk):
    order = np.argsort(-risk, kind="stable")
    s = risk[order]
    keep = np.r_[s[1:] != s[:-1], True]
    cuts = np.r_[np.nextafter(1.0, 2.0), s[keep]]
    tp = np.r_[0, np.cumsum(y[order])[keep]]
    fp = np.r_[0, np.cumsum(~y[order])[keep]]
    f1 = 2 * tp / (y.sum() + tp + fp)
    top = np.argmax(f1)
    constrained = np.argmax(np.where(fp <= (~y).sum() * 0.05, tp, -1))
    return dict(default=0.5, f1=float(cuts[top]), low_fpr=float(cuts[constrained]))


def calibrated(p, t):
    return softmax(np.log(np.clip(p, 1e-12, 1)) / t, axis=-1)


def fit(d, roots):
    files = {f.stem: f for root in roots for f in sorted(root.glob("*.npz"))}
    require(len(files) == 11, "missing candidate")

    def matrix(s):
        z = []
        for f in files.values():
            with np.load(f, allow_pickle=False) as data:
                z.append(data[s].reshape(-1, 4))
        return np.stack(z, axis=1)

    def design(z):
        return np.log(np.clip(z, 1e-10, 1)).reshape(len(z), -1)

    model = LogisticRegression(max_iter=600).fit(design(matrix("train")), labels("train")[128:].ravel())
    np.savez(d / "stack.npz", coef=model.coef_, bias=model.intercept_)

    def candidates(split):
        p = matrix(split)
        scores = dict(zip(files, p.transpose(1, 0, 2), strict=True))
        scores.update(mean=p.mean(1), stack=model.predict_proba(design(p)))
        return scores

    y = labels("calibration").ravel()
    temperatures = {}
    for name, p in candidates("calibration").items():
        temperatures[name] = min(TEMPS, key=lambda t: log_loss(y, calibrated(p, t)))

    def score(split):
        return {name: calibrated(z, temperatures[name]) for name, z in candidates(split).items()}

    v = labels("validation").ravel()
    rows = []
    for name, p in score("validation").items():
        rows.append(
            dict(
                model=name,
                temperature=temperatures[name],
                joint_nll=log_loss(v, p),
                **tune_thresholds(v > 0, 1 - p[:, 0]),
            )
        )
    winner = min(rows, key=lambda r: r["joint_nll"])
    csvout(d / "selection.csv", rows)
    dump(d / "frozen.json", dict(winner=winner, components=list(files), models=rows))
    print("Selected on validation", winner, flush=True)
    for split in SPLITS[2:]:
        predictions = score(split)
        weight = np.std([1 - predictions[name][:, 0] for name in files], axis=0)
        bundle = {
            k: p.reshape(-1, 40, 4)
            for k, p in predictions.items()
            if split not in ("drift", "shift") or k == winner["model"]
        }
        np.savez(d / (split + ".npz"), **bundle, uncertainty=weight.reshape(-1, 40))
    return dict(validated=True, winner=winner["model"], candidates=len(rows))


def run(d):
    return fit(d, [path("trees"), path("neural")])
