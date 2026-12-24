"""An independent process on RTX. No checkpoint selection or new outcome testing."""

import csv
import os
import numpy as np
from cyberguard.common import sha, load, dump, csvout, require
from cyberguard.local import hardware
from . import actors, models, cohort
from .pipeline import path, result, plan


def read(f):
    with f.open(newline="") as src:
        return list(csv.DictReader(src))


def repeat_inference(d):
    d.mkdir()
    require(result("actors")["usable"], "missing source")
    fresh = actors.calls(d, False)
    require(fresh["usable"], "inference quality")
    baseline = path("actors")
    old_meta = load(baseline / "inference.json")
    new_meta = load(d / "inference.json")
    rows = []
    for role in ("actor", "judge"):
        require(
            all(old_meta[role][k] == new_meta[role][k] for k in ("model", "precision", "calls")),
            "model conditions",
        )
        prior = read(baseline / (role + ".csv"))
        new = read(d / (role + ".csv"))
        require(len(prior) == len(new) == fresh["calls_each"], "incomplete")
        for a, b in zip(prior, new, strict=True):
            require(all(a[k] == b[k] for k in ("prefix", "tokens", "error", "timeout")), "different inputs")
        match = sum(a["answer"] == b["answer"] for a, b in zip(prior, new, strict=True))
        rows.append(
            dict(
                role=role,
                n=len(new),
                inputs_matched=True,
                matches=match,
                mismatches=len(new) - match,
                old_p95_ms=old_meta[role]["latency_ms"]["95"],
                new_p95_ms=new_meta[role]["latency_ms"]["95"],
                old_peak_mib=old_meta[role]["peak_gpu_mib"],
                new_peak_mib=new_meta[role]["peak_gpu_mib"],
            )
        )
    with (
        np.load(baseline / "outputs.npz", allow_pickle=False) as one,
        np.load(d / "outputs.npz", allow_pickle=False) as two,
    ):
        require(set(one.files) == set(two.files) == {"submit", "risk"}, "missing choices")
        exact = all(np.array_equal(one[k], two[k], equal_nan=True) for k in one.files)
    return rows, exact


def refit(d):
    from safetensors.torch import load_file
    import torch

    d.mkdir()
    root = path("fit")
    cfg = load(root / "frozen.json")
    require(result("fit")["frozen"] == sha(root / "frozen.json"), "frozen model")
    x, y, early, mu, sigma = models.fitting()
    clean = {}
    rows = []
    records = []
    for seed in plan()["mlp_seeds"]:
        name = f"net_{seed}"
        file = name + ".safetensors"
        new, history, perf = models.neural(x, y, early, seed, d / file, plan()["epochs"])
        old = load_file(str(root / file), device="cpu")
        require(set(new) == set(old), "parameter names")
        matches = all(torch.equal(new[k], old[k]) for k in new)
        error = max(float((new[k] - old[k]).abs().max()) for k in new)
        clean[name] = new
        records += history
        rows.append(
            dict(
                model=name,
                tensors=len(new),
                bitwise=matches,
                max_abs_error=error,
                file_hash_equal=sha(root / file) == sha(d / file),
                **perf,
            )
        )
    csvout(d / "training.csv", records)
    prediction = []
    for split in ("test", "transfer"):
        prefix = cohort.partition(split)
        probs = models.logits(clean, (models.matrix(prefix) - mu) / sigma)
        with np.load(root / (split + ".npz"), allow_pickle=False) as saved:
            for name, v in probs.items():
                p = models.probs(v, cfg["temperatures"][name]).reshape(saved[name].shape)
                require(np.isfinite(p).all(), "nonfinite forecast")
                prediction.append(
                    dict(
                        split=split,
                        model=name,
                        n=prefix["id"].size,
                        bitwise=np.array_equal(p, saved[name]),
                        max_abs_error=float(np.abs(p - saved[name]).max()),
                    )
                )
    return rows, prediction, sha(d / "training.csv") == sha(root / "training.csv")


def run(d):
    import torch

    device = hardware(torch, os.environ)
    replay, exact = repeat_inference(d / "inference")
    trained, preds, loss_equal = refit(d / "fit")
    csvout(d / "inference_replay.csv", replay)
    csvout(d / "training_replay.csv", trained)
    csvout(d / "refit_predictions.csv", preds)
    report = dict(
        validated=True,
        hardware=device,
        external="BLOCKED",
        inference=replay,
        choices_identical=exact,
        weights_identical=all(r["bitwise"] for r in trained),
        training_loss_identical=loss_equal,
        predictions_identical=all(r["bitwise"] for r in preds),
        seeds=plan()["mlp_seeds"],
    )
    dump(d / "cold_replay.json", report)
    print("Cold verification", report, flush=True)
    return report
