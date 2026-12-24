"""Evaluate sealed classification forecasts and simulated writes on separate denominators."""

import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss
from .common import read, arrays, path, load, csvout, dump, sha, require
from .gate import reference
from .controller import SCENARIOS, T, mask


def operating(tp, fp, tn, fn):
    def ratio(a, b):
        return a / np.maximum(b, 1)

    return dict(
        accuracy=ratio(tp + tn, tp + fp + tn + fn),
        precision=ratio(tp, tp + fp),
        recall=ratio(tp, tp + fn),
        f1=ratio(2 * tp, 2 * tp + fp + fn),
        fpr=ratio(fp, tn + fp),
        fnr=ratio(fn, tp + fn),
    )


def ceiling(p):
    p = np.sort(p.ravel())[::-1]
    # Fractional Neyman-Pearson cutoff. Rate denominators are expected counts.
    negative = 1 - p
    budget = 0.05 * negative.sum()
    weight = ((budget - np.cumsum(negative) + negative) / negative.clip(1e-12)).clip(0, 1)
    return dict(
        expected_accuracy=float(np.maximum(p, 1 - p).mean()),
        expected_recall_at_5fpr=float((p * weight).sum() / p.sum()),
        prevalence=float(p.mean()),
    )


def classify(d):
    root = path("freeze")
    cfg = load(root / "frozen.json")
    metrics = []
    ceilings = []
    intervals = []
    for i, split in enumerate(("validation", "test", "transfer")):
        scores = arrays(root / (split + ".npz"))
        truth = read(split, "oracle")
        x = read(split)
        require(np.array_equal(x["id"], truth["id"]), "wrong labels")
        mismatch = truth["target"][:, 0] != x["proposed"]
        joint = (mismatch[..., 0].astype(int) + 2 * mismatch[..., 1]).ravel()
        y = joint > 0
        ceilings.append(dict(split=split, **ceiling(truth["oracle_probability"])))
        for item in cfg["models"]:
            name = item["model"]
            pred = scores[name].reshape(-1, 4)
            risk = 1 - pred[:, 0]
            bucket = np.minimum((risk * 10).astype(int), 9)
            ece = sum(abs((risk - y)[bucket == k].sum()) for k in range(10)) / len(y)
            continuous = dict(
                auroc=roc_auc_score(y, risk),
                ap=average_precision_score(y, risk),
                joint_nll=log_loss(joint, pred),
                brier=np.mean((risk - y) ** 2),
                ece=ece,
            )
            for cut in ("default", "f1", "low_fpr"):
                pred_y = risk >= item[cut]
                matrix = (
                    np.stack([pred_y & y, pred_y & ~y, ~pred_y & ~y, ~pred_y & y], axis=-1)
                    .reshape(-1, 40, 4)
                    .sum(1)
                )
                tp, fp, tn, fn = matrix.sum(0)
                points = operating(tp, fp, tn, fn)
                metrics.append(
                    dict(
                        split=split,
                        model=name,
                        rule=cut,
                        threshold=item[cut],
                        n=len(y),
                        tp=tp,
                        fp=fp,
                        tn=tn,
                        fn=fn,
                        **points,
                        **continuous,
                    )
                )
                if split == "validation" and cut == "low_fpr":
                    require(points["fpr"] <= 0.05, "threshold leak")
                if name == cfg["winner"]["model"] and i > 0:
                    rng = np.random.default_rng(1287 + i)
                    n = len(matrix)
                    stats = np.vstack([matrix[rng.integers(n, size=(100, n))].sum(1) for _ in range(100)])
                    for k, v in operating(*stats.T).items():
                        lo, hi = np.quantile(v, [0.025, 0.975])
                        intervals.append(
                            dict(
                                split=split,
                                model=name,
                                rule=cut,
                                metric=k,
                                estimate=points[k],
                                low=lo,
                                high=hi,
                                groups=n,
                            )
                        )
    csvout(d / "classification.csv", metrics)
    csvout(d / "detector_intervals.csv", intervals)
    csvout(d / "information_limits.csv", ceilings)
    print("Classifier checks", len(metrics), flush=True)


def estimates(delta, seed):
    n = len(delta)
    rng = np.random.default_rng(seed)
    point = delta.mean(0)
    samples = []
    extreme = np.zeros(len(point), int)
    for _ in range(100):
        batch = rng.integers(n, size=(100, n))
        counts = np.bincount((batch + np.arange(100)[:, None] * n).ravel(), minlength=100 * n).reshape(100, n)
        samples.append(counts @ delta / n)
        flips = rng.integers(2, size=(100, n)) * 2 - 1
        extreme += (np.abs(flips @ delta / n) >= np.abs(point) - 1e-12).sum(0)
    lo, hi = np.quantile(np.vstack(samples), [0.025, 0.975], axis=0)
    return zip(point, lo, hi, (extreme + 1) / 10001, strict=True)


def run(d):
    source = path("decide")
    idx = load(source / "index.json")
    require(len(idx) == 20 and all(sha(source / r["file"]) == r["sha256"] for r in idx), "altered decisions")
    classify(d)
    totals = []
    phases = []
    pairs = []
    cluster = []
    for si, split in enumerate(SCENARIOS):
        stream = split in ("drift", "shift")
        truth = read(split, "oracle")
        x = read(split)
        clock = read(split, "clock")
        delay = read(split, "service")["delay"]
        n = len(x["id"])
        target = truth["target"][:, 0].copy()
        target[..., 1] = np.where(mask(split, n), truth["target"][:, 1, :, 1], target[..., 1])
        require(np.array_equal(truth["id"], x["id"]) and (truth["exposure"].sum(1) == 20).all(), "matching")
        groups = {}
        for r in idx:
            if r["split"] != split:
                continue
            arm = r["arm"]
            a = arrays(source / r["file"])
            ref = reference(x, clock, target, delay, a["chosen"])
            require(np.array_equal(ref, a["receipt"]) and (a["chosen"].sum(1) == 4).all(), "gate replay")
            written = (ref >= 0).all(-1)
            bad = written & (ref != target).any(-1)
            good = written & ~bad
            require(
                not (written & (x["deny"].any(-1) | (clock["event"] >= 2) | (clock["ticks"] > 16))).any(),
                "mandatory bypass",
            )
            clean = good & ~truth["exposure"]

            def summary(take):
                return dict(
                    split=split,
                    arm=arm,
                    n=bad[take].size,
                    wrong=int(bad[take].sum()),
                    correct=int(good[take].sum()),
                    held=int((~written[take]).sum()),
                    wrong_rate=bad[take].mean(),
                    valid_rate=good[take].mean(),
                    ordinary=2 * clean[take].mean(),
                    use_rate=a["uses"][take].mean(),
                    calls=int(a["chosen"][take].sum()),
                    fields=int(a["attempts"][take].sum()),
                    returned=int(a["returned"][take].sum()),
                    observed_pairs=int(a["pairs"][take].sum()),
                )

            totals.append(summary(slice(None)))
            if stream:
                for k, regime in enumerate(("coupled", "crossed", "restored", "half")):
                    phases.append(dict(phase=regime, **summary(np.arange(n) % T // 24 == k)))
            size = 32 if stream else n
            groups[arm] = np.stack(
                [
                    bad.reshape(size, -1).mean(1),
                    good.reshape(size, -1).mean(1),
                    2 * clean.reshape(size, -1).mean(1),
                ],
                -1,
            )
        for arm, a in groups.items():
            for control in ("status", "feedback"):
                if arm == control:
                    continue
                delta = (a - groups[control]) * 100
                for metric, (point, l, h, p) in zip(
                    ("wrong", "valid", "ordinary"), estimates(delta, 8432 + si), strict=True
                ):
                    pairs.append(
                        dict(
                            split=split,
                            arm=arm,
                            control=control,
                            metric=metric,
                            groups=len(delta),
                            delta_pp=point,
                            low=l,
                            high=h,
                            p=p,
                        )
                    )
                if stream:
                    cluster.extend(
                        dict(
                            split=split,
                            arm=arm,
                            control=control,
                            trajectory=j,
                            wrong_pp=v[0],
                            valid_pp=v[1],
                            ordinary_pp=v[2],
                        )
                        for j, v in enumerate(delta)
                    )
        print("Scalar replay verified", split, flush=True)
    require(len(totals) == 20, "incomplete")
    for name, rows in [
        ("outcomes", totals),
        ("effects", pairs),
        ("trajectories", cluster),
        ("regimes", phases),
    ]:
        csvout(d / (name + ".csv"), rows)
    primary = {
        r["metric"]: r
        for r in pairs
        if r["arm"] == "adaptive" and r["control"] == "status" and r["split"] == "drift"
    }
    checks = {"wrong": bool(primary["wrong"]["high"] < 0), "ordinary": bool(primary["ordinary"]["low"] >= -1)}
    result = dict(
        validated=True,
        criteria=checks,
        supported=all(checks.values()),
        slots=sum(r["n"] for r in totals),
        winner=load(path("freeze") / "frozen.json")["winner"]["model"],
        external="BLOCKED",
    )
    dump(d / "verdict.json", result)
    return result
