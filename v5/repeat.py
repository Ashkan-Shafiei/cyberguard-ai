"""Separate GPU training replay using the same cohorts, seeds and hyperparameters."""

import numpy as np
from .common import path, arrays, csvout, dump, require


def run(d):
    from . import nets
    from safetensors.torch import load_file
    import torch

    report = nets.fit(d)
    source = path("neural")
    rows = []
    for name in nets.NAMES:
        matches = 0
        for k in range(4):
            file = f"{name}_{k}.safetensors"
            new, old = load_file(str(d / file)), load_file(str(source / file))
            require(set(new) == set(old), "weight schema")
            matches += int(all(torch.equal(new[key], old[key]) for key in old))
        current, saved = [arrays(root / (name + ".npz")) for root in (d, source)]
        require(set(current) == set(saved), "prediction schema")
        diff = max(float(np.abs(current[key] - saved[key]).max()) for key in current)
        rows.append(dict(model=name, identical_folds=matches, folds=4, largest_probability_difference=diff))
    csvout(d / "gpu_replay.csv", rows)
    report["exact"] = all(
        r["identical_folds"] == 4 and r["largest_probability_difference"] == 0 for r in rows
    )
    dump(d / "gpu_replay.json", report)
    return report
