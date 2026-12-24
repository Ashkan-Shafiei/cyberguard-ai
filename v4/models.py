"""Train-only four-way error forecasts, separate temperature fitting, sealed policy scores."""

import time, os
import numpy as np
from cyberguard.common import sha, dump, csvout, require, memory_mib
from cyberguard.local import hardware
from .cohort import NAMES, training, partition
from .pipeline import plan


def matrix(x):
    return x["x"].reshape(-1, len(NAMES)).astype(float)


def probs(logits, temp=1):
    z = (logits - logits.max(axis=-1, keepdims=True)) / temp
    a = np.exp(z)
    return a / a.sum(-1, keepdims=True)


def nll(p, y):
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean())


def standardize(raw):
    a = raw.mean(0)
    b = raw.std(0).clip(1.0e-7)
    return a, b


def classical(name, x, y):
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import HistGradientBoostingClassifier

    if name == "logistic":
        model = LogisticRegression(C=1.0, max_iter=300)
    else:
        model = HistGradientBoostingClassifier(
            learning_rate=0.09,
            max_iter=70,
            max_leaf_nodes=15,
            min_samples_leaf=40,
            l2_regularization=1.0,
            random_state=42,
            early_stopping=False,
        )
    model.fit(x, y)
    require(np.array_equal(model.classes_, np.arange(4)), "class encoding")
    return model


def neural(x, y, early, seed, dest, epochs=30):
    import torch
    from torch import nn
    from safetensors.torch import save_file

    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    net = nn.Sequential(
        nn.Linear(x.shape[1], 48), nn.SiLU(), nn.Linear(48, 24), nn.SiLU(), nn.Linear(24, 4)
    ).cuda()
    optimize = torch.optim.AdamW(net.parameters(), lr=0.004, weight_decay=0.005)
    xx = torch.as_tensor(x, dtype=torch.float32, device="cuda")
    yy = torch.as_tensor(y, dtype=torch.long, device="cuda")
    rng = np.random.default_rng(seed)
    train = np.flatnonzero(~early)
    hold = torch.as_tensor(np.flatnonzero(early), device="cuda")
    best = np.inf
    saved = None
    log = []
    for epoch in range(1, epochs + 1):
        net.train()
        order = torch.as_tensor(rng.permutation(train), device="cuda")
        accum = torch.zeros((), device="cuda")
        for idx in order.split(512):
            optimize.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(net(xx[idx]), yy[idx])
            loss.backward()
            optimize.step()
            accum += loss.detach() * len(idx)
        net.eval()
        with torch.no_grad():
            current = nn.functional.cross_entropy(net(xx[hold]), yy[hold]).item()
        require(np.isfinite(current) and torch.isfinite(accum).item(), "nonfinite loss")
        log.append(dict(seed=seed, epoch=epoch, train_loss=accum.item() / len(train), early_loss=current))
        if current < best - 1e-6:
            saved = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            best = current
            peak = epoch
        if epoch - peak >= plan()["patience"]:
            break
    save_file(saved, str(dest))
    return (
        saved,
        log,
        dict(
            epochs=epoch,
            best_epoch=peak,
            parameters=sum(t.numel() for t in saved.values()),
            peak_gpu_mib=torch.cuda.max_memory_allocated() / 2**20,
        ),
    )


def forward(params, x):
    # Model file is tensor-only. Identical vectorized CPU scoring in the fit and replication steps.
    from scipy.special import expit

    for i in ("0", "2", "4"):
        x = x @ params[i + ".weight"].numpy().T + params[i + ".bias"].numpy()
        if i != "4":
            x = x * expit(x)
    return x


def logits(models, x):
    scores = {
        name: m.decision_function(x) if name in ("logistic", "boost") else forward(m, x)
        for name, m in models.items()
    }
    joined = np.stack([scores[f"net_{s}"] for s in plan()["mlp_seeds"]])
    scores["mean_logits"] = joined.mean(0)
    return scores


def fitting():
    prefix, y = training("train")
    raw = matrix(prefix)
    early = np.repeat(np.arange(len(prefix["id"])) % 8 == 7, prefix["id"].shape[1])
    center, scale = standardize(raw[~early])
    return (raw - center) / scale, y, early, center, scale


def run(d):
    import torch

    hw = hardware(torch, os.environ)
    config = plan()
    models = {}
    perf = []
    history = []
    x, y, early, a, b = fitting()
    np.savez(d / "preprocess.npz", mean=a, scale=b)
    for name in ("logistic", "boost"):
        t = time.perf_counter()
        models[name] = classical(name, x[~early], y[~early])
        perf.append(dict(model=name, training_s=time.perf_counter() - t, peak_process_mib=memory_mib()))
    for seed in config["mlp_seeds"]:
        t = time.perf_counter()
        name = "net_" + str(seed)
        models[name], rows, info = neural(x, y, early, seed, d / (name + ".safetensors"), config["epochs"])
        perf.append(
            dict(model=name, training_s=time.perf_counter() - t, peak_process_mib=memory_mib(), **info)
        )
        history += rows
    np.savez(d / "linear.npz", coefficients=models["logistic"].coef_, intercept=models["logistic"].intercept_)
    c, cy = training("calibration")
    v, vy = training("validation")
    ca = logits(models, (matrix(c) - a) / b)
    va = logits(models, (matrix(v) - a) / b)
    grid = []
    metrics = []
    temperatures = {}
    for name in ca:
        rows = [
            dict(model=name, temperature=t, nll=nll(probs(ca[name], t), cy)) for t in config["temperature"]
        ]
        grid += rows
        t = min(rows, key=lambda r: r["nll"])["temperature"]
        temperatures[name] = t
        metrics.append(
            dict(
                model=name,
                temperature=t,
                validation_nll=nll(probs(va[name], t), vy),
                uncalibrated_nll=nll(probs(va[name]), vy),
            )
        )
    win = min(metrics, key=lambda m: m["validation_nll"])["model"]
    frozen = dict(
        model=win,
        temperatures=temperatures,
        inputs=NAMES,
        n_train=int(sum(~early)),
        early=int(sum(early)),
        algorithm="exhaustive joint cost then exactly two conditional replacement reads",
        classes=["none", "left", "right", "both"],
        training_artifacts={f.name: sha(f) for f in d.iterdir() if f.suffix in (".safetensors", ".npz")},
        plan_sha256=sha("v4/plan.json"),
        protocol_sha256=sha("docs/v4/protocol.md"),
    )
    dump(d / "frozen.json", frozen)
    csvout(d / "training.csv", history)
    csvout(d / "timing.csv", perf)
    csvout(d / "calibration.csv", grid)
    csvout(d / "selection.csv", metrics)
    print("Selected on validation", win, metrics, flush=True)
    for split in ("test", "transfer"):
        pre = partition(split)
        raw = logits(models, (matrix(pre) - a) / b)
        scores = {
            name: probs(l, temperatures[name]).reshape((*pre["id"].shape, 4)) for name, l in raw.items()
        }
        require(all(np.isfinite(v).all() for v in scores.values()), "invalid prediction")
        np.savez(d / (split + ".npz"), **scores)
    return dict(
        validated=True, winner=win, hardware=hw, frozen=sha(d / "frozen.json"), models=list(temperatures)
    )
