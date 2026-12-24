"""Small offline helpers shared by the experiment and the reproduction runner."""

import csv, json, hashlib, os
from pathlib import Path


def require(cond, message):
    if not cond:
        raise ValueError(message)


def sha(file):
    with open(file, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def dump(file, data):
    Path(file).write_text(json.dumps(data, sort_keys=True, allow_nan=False, indent=2) + "\n")


def load(file):
    return json.loads(Path(file).read_text())


def csvout(file, rows):
    require(len(rows) > 0, "no rows")
    with open(file, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def path(stage):
    root = Path(os.environ.get("CG_RUN", "runs/v5"))
    return root / load(root / "ledger.json")["done"][stage]


def arrays(file):
    import numpy as np

    with np.load(file, allow_pickle=False) as archive:
        return dict(archive)


def read(split, kind="prefix"):
    return arrays(path("data") / f"{split}.{kind}.npz")


SPLITS = ("train", "calibration", "validation", "test", "transfer", "drift", "shift")


def labels(split):
    import numpy as np

    require(split in ("train", "tune", "calibration", "validation"), "sealed")
    x = read(split)
    y = read(split, "oracle")
    require(np.array_equal(x["id"], y["id"]), "wrong pairing")
    stale = x["proposed"] != y["target"][:, 0]
    return stale[..., 0].astype(int) + 2 * stale[..., 1]


def folds():
    import numpy as np

    groups = np.arange(128, 640)
    for k in range(4):
        yield groups[groups % 4 != k], groups[groups % 4 == k]
