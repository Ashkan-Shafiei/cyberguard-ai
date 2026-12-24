"""Classical controls, a bounded tuning study and disjoint prediction folds."""

import time
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .common import read, labels, folds, SPLITS, require, csvout, dump

NAMES = ("base", "expanded", "xgb", "cat", "light")


def estimator(name, params):
    if name in ("base", "expanded"):
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=300))
    opts = dict(
        n_estimators=params["trees"],
        learning_rate=params["rate"],
        max_depth=params["depth"],
        random_state=574,
        n_jobs=2,
    )
    if name == "xgb":
        from xgboost import XGBClassifier

        return XGBClassifier(**opts, tree_method="hist")
    if name == "cat":
        from catboost import CatBoostClassifier

        opts.pop("n_jobs")
        return CatBoostClassifier(**opts, thread_count=2, verbose=False, allow_writing_files=False)
    from lightgbm import LGBMClassifier

    return LGBMClassifier(**opts, verbosity=-1, num_leaves=15, deterministic=True, force_col_wise=True)


def fit(d):
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    data = {s: read(s)["features"] for s in (*SPLITS, "tune")}
    y = labels("train")
    validation = labels("tune").ravel()
    params = {}
    timings = []
    results = []
    for name in NAMES:
        start = time.monotonic()
        width = 12 if name == "base" else 25

        def X(s, idx=slice(None)):
            return data[s][idx, :, :width].reshape(-1, width)

        if name in ("base", "expanded"):
            params[name] = {}
        else:
            study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=361), direction="minimize")
            for _ in range(4):
                t = study.ask()
                cfg = dict(
                    trees=t.suggest_categorical("trees", [45, 85, 125]),
                    rate=t.suggest_float("rate", 0.035, 0.13, log=True),
                    depth=t.suggest_int("depth", 3, 6),
                )
                model = estimator(name, cfg).fit(X("train", slice(128)), y[:128].ravel())
                score = log_loss(validation, model.predict_proba(X("tune")))
                study.tell(t, score)
                results.append(dict(model=name, trial=t.number, **cfg, tune_nll=score))
            params[name] = study.best_params
        output = {s: np.zeros((*data[s].shape[:2], 4)) for s in SPLITS}
        for train, held in folds():
            require(not np.intersect1d(train, held).size, "fold leak")
            clf = estimator(name, params[name]).fit(X("train", train), y[train].ravel())
            require(np.array_equal(clf.classes_, np.arange(4)), "encoding")
            for s in SPLITS:
                idx = held if s == "train" else slice(None)
                output[s][idx] += clf.predict_proba(X(s, idx)).reshape(-1, 40, 4) / (1 if s == "train" else 4)
        output["train"] = output["train"][128:]
        require(all(np.allclose(z.sum(-1), 1) for z in output.values()), "missing inputs")
        np.savez(d / (name + ".npz"), **output)
        timings.append(dict(model=name, seconds=time.monotonic() - start))
        print(timings[-1], params[name], flush=True)
    csvout(d / "search.csv", results)
    csvout(d / "timing.csv", timings)
    dump(d / "parameters.json", params)
    return dict(validated=True, models=list(NAMES))


def run(d):
    return fit(d)
