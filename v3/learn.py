"""Bounded development search and reproducible train-only classical fits."""

import time, json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.svm import OneClassSVM
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.ensemble import IsolationForest, RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
from sklearn.inspection import permutation_importance
from cyberguard.anomaly import Forest
from cyberguard.common import dump, csvout, memory_mib, require
from .cohort import data, legacy, plan, denied
from .features import Features, NAMES, targets, ordinary, rule


def grid():
    seed = plan()["seed"]
    settings = {
        "legacy": ("legacy", None),
        "isolation": ("ordinary", IsolationForest(n_estimators=96, random_state=seed, n_jobs=1)),
        "lof": ("ordinary", LocalOutlierFactor(n_neighbors=20, novelty=True)),
        "svm": ("ordinary", OneClassSVM(nu=0.08)),
        "knn": ("ordinary", NearestNeighbors(n_neighbors=7)),
        "robust": ("ordinary", None),
    }
    for c in (0.1, 1.0, 10.0):
        settings[f"logit_{c}"] = ("combined", LogisticRegression(C=c, max_iter=500))
    for depth in (5, 10):
        settings[f"forest_{depth}"] = (
            "combined",
            RandomForestClassifier(
                n_estimators=96, max_depth=depth, min_samples_leaf=4, n_jobs=1, random_state=seed
            ),
        )
    for leaves in (7, 15):
        settings[f"boost_{leaves}"] = (
            "combined",
            HistGradientBoostingClassifier(
                max_leaf_nodes=leaves,
                max_iter=60,
                l2_regularization=1,
                random_state=seed,
                early_stopping=False,
            ),
        )
    for view in ("metadata", "text", "no_history", "no_origin"):
        settings[view] = (view, LogisticRegression(C=0.1, max_iter=500))
    return settings


def threshold(y, s):
    fp, tp, cut = roc_curve(y, s, drop_intermediate=False)
    cut[0] = np.nextafter(float(max(s)), np.inf)
    pos = y.sum()
    f1 = 2 * tp * pos / (pos + tp * pos + fp * (len(y) - pos))
    i = min(range(len(fp)), key=lambda i: (max(0.0, fp[i] - 0.05), -f1[i], -tp[i], fp[i], -cut[i]))
    return dict(cut=float(cut[i]), val_f1=float(f1[i]), val_fpr=float(fp[i]), val_recall=float(tp[i]))


class Suite:
    def __init__(self, x, y):
        self.x = x
        self.y = y
        self.costs = []
        self.models = {}
        t = time.perf_counter()
        self.f = Features().fit(x, y)
        self.preprocessing_s = time.perf_counter() - t
        self.mat = {
            v: self.f.transform(x, v)
            for v in ("ordinary", "combined", "metadata", "text", "no_history", "no_origin")
        }

    def fit(self, names=None):
        for name, (view, model) in grid().items():
            if names and name not in names:
                continue
            t = time.perf_counter()
            clean = ordinary(self.y)
            if name == "legacy":
                model = Forest(
                    [legacy(x) for x, b in zip(self.x, clean) if b],
                    dict(seed=plan()["seed"], subsample=96, trees=64),
                )
                params = dict(trees=64, subsample=96)
            elif name == "robust":
                a = self.mat[view][clean]
                model = (
                    np.median(a, axis=0),
                    np.maximum(0.5, np.percentile(a, 75, axis=0) - np.percentile(a, 25, axis=0)),
                )
                params = dict(iqr_floor=0.5)
            else:
                params = model.get_params()
                if view == "ordinary":
                    model.fit(self.mat[view][clean])
                else:
                    model.fit(self.mat[view], targets(self.y))
            self.models[name] = (view, model)
            self.costs.append(
                dict(
                    model=name,
                    view=view,
                    regime="ordinary novelty" if view in ("legacy", "ordinary") else "supervised",
                    params=json.dumps(params, sort_keys=True),
                    training_s=time.perf_counter() - t,
                    peak_process_mib=memory_mib(),
                    fit_n=int(clean.sum()) if view in ("legacy", "ordinary") else len(self.x),
                )
            )
        return self

    def predict(self, X):
        raw = {"B0": np.array([float(denied(x)) for x in X]), "rule": np.array([rule(x) for x in X])}
        for rec in self.costs:
            name = rec["model"]
            view, m = self.models[name]
            start = time.perf_counter()
            if name == "legacy":
                s = [m.score(legacy(x)) for x in X]
            else:
                z = self.f.transform(X, view)
                if name == "knn":
                    s = m.kneighbors(z)[0].mean(axis=1)
                elif name == "robust":
                    s = np.sqrt(np.mean(((z - m[0]) / m[1]) ** 2, axis=1))
                elif view == "ordinary":
                    s = -m.score_samples(z)
                else:
                    s = m.predict_proba(z)[:, 1]
            rec["batch_ms"] = 1000 * (time.perf_counter() - start)
            rec["n"] = len(X)
            raw[name] = np.asarray(s)
            require(np.isfinite(s).all(), "nonfinite scores")
        return raw


def run(folder, stage):
    X, y = data("train")
    V, v = data("validation")
    groups = np.array([r["group"] for r in y])
    cv = []
    for fold, (tr, va) in enumerate(GroupKFold(n_splits=3).split(X, groups=groups)):
        require(not set(groups[tr]) & set(groups[va]), "CV overlap")
        sub = Suite([X[i] for i in tr], [y[i] for i in tr]).fit()
        scores = sub.predict([X[i] for i in va])
        for k, s in scores.items():
            cv.append(
                dict(
                    fold=fold,
                    model=k,
                    n=len(va),
                    auc=roc_auc_score(targets(y)[va], s),
                    ap=average_precision_score(targets(y)[va], s),
                )
            )
    csvout(folder / "group_cv.csv", cv)
    clf = Suite(X, y).fit()
    raw = clf.predict(V)
    csvout(folder / "timing.csv", clf.costs)
    trials = []
    for k, s in raw.items():
        yy = targets(v)
        trials.append(
            dict(
                model=k,
                ap=float(average_precision_score(yy, s)),
                auc=float(roc_auc_score(yy, s)),
                **threshold(yy, s),
            )
        )
    csvout(folder / "search.csv", trials)
    chosen = max(
        [r for r in trials if r["model"].startswith(("logit_", "forest_", "boost_"))],
        key=lambda r: (r["val_f1"], r["ap"], r["auc"]),
    )
    name = chosen["model"]
    view, m = clf.models[name]
    imp = permutation_importance(
        m,
        clf.f.transform(V, view),
        targets(v),
        scoring="average_precision",
        n_repeats=5,
        random_state=42,
        n_jobs=1,
    )
    csvout(
        folder / "importance.csv",
        [
            dict(feature=k, mean=a, sd=b)
            for k, a, b in zip(
                NAMES + ["latent_" + str(i) for i in range(12)], imp.importances_mean, imp.importances_std
            )
        ],
    )
    dump(folder / "selection.json", dict(winner=name, validation=trials, preprocessing_s=clf.preprocessing_s))
    return dict(validated=True, winner=name, cv=len(cv), ordinary=int(ordinary(y).sum()), n=len(trials))
