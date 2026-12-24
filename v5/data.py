"""Generate independent work batches and two conditional draws per visible prefix."""

import numpy as np
from .common import require, sha, csvout, dump

SIZES = dict(
    train=640, tune=160, calibration=160, validation=192, test=1024, transfer=512, drift=3072, shift=3072
)
SPLITS = tuple(SIZES)
CONFIG = dict(seed=932741, streams=[40013, 52009, 68071, 91229], groups=SIZES, actions=40)
PUBLIC = (
    "x",
    "source",
    "proposed",
    "availability",
    "deny",
    "id",
    "severity",
    "role",
    "domain",
    "stream",
    "tie",
    "missing",
)
NAMES = (
    "age_l",
    "age_r",
    "traffic_l",
    "traffic_r",
    "lag_l",
    "lag_r",
    "burst",
    "joint_import",
    "warning",
    "multi",
    "length",
    "sensitive",
)
WORLDS = ("AA", "BB", "AB", "BA")


def generate(split):
    cfg = CONFIG
    n = cfg["groups"][split]
    rows = cfg["actions"]
    shape = (n, rows)
    held = split in ("transfer", "shift")
    blocks = []
    for k, seed in enumerate(cfg["streams"]):
        rng = np.random.default_rng([cfg["seed"], seed, SPLITS.index(split)])
        g = n // 4
        size = (g, rows)
        a = size + (2,)
        # Every reference shard is represented. Each appears on only one side.
        source = np.stack(
            [
                np.stack(
                    [
                        rng.permutation(np.r_[np.arange(6), rng.integers(6, size=rows - 6)]) + 6 * side
                        for side in range(2)
                    ],
                    axis=-1,
                )
                for _ in range(g)
            ]
        )
        group = np.arange(g)[:, None, None]
        traffic = rng.beta(2, 2, (g, 12))
        lag = rng.beta(2, 3, (g, 12))
        availability = 0.996 - 0.065 * traffic - 0.025 * lag
        if held:
            availability -= 0.03
        online = rng.random((g, 12)) < availability
        delay = rng.integers(1, 5, (g, 12))
        delay[~online] = 5
        observed = traffic[group, source]
        sync = lag[group, source]
        age = rng.beta(1.7, 2.4, a)
        exposure = np.stack([rng.permutation(np.arange(rows) % 2) for _ in range(g)]).astype(bool)
        burst = rng.beta(1.8, 2, size)
        joint = rng.random(size) < 0.62
        warning = rng.random(size) < (0.15 + 0.50 * exposure)
        role = rng.random(size) < 0.55
        depth = rng.integers(4, 26, size) + 7 * role + 7 * held
        sensitive = rng.random(size) < 0.4
        severity = 1 + 2 * sensitive
        domain = np.full(g, 3) if held else rng.integers(0, 3, size=g)
        x = np.concatenate(
            [age, observed, sync, np.stack([burst, joint, warning, role, depth / 40, sensitive], axis=-1)],
            axis=-1,
        )
        # Disturbances apply before either snapshot can be queried. No policy is referenced.
        # The two replicas use independent random innovations conditioned on this prefix.
        proposed = rng.integers(0, 97, a)
        if held:
            # Event clocks use competing independent edits and a rescheduling event.
            # A common event can move both keys even if their individual clocks did not ring.
            independent = 0.015 + 0.49 * age**2 + 0.20 * observed * sync + 0.09 * role[..., None]
            shared = (0.006 + 0.23 * burst + 0.43 * exposure) * (0.15 + 0.85 * joint)
            edits = rng.poisson(independent, size=(2, *a)) + rng.poisson(shared, size=(2, *size))[..., None]
            current = (proposed[None] + edits) % 97
        else:
            logits = (
                -3.9
                + 1.6 * age
                + 1.15 * observed
                + 0.95 * sync
                + 0.85 * burst[..., None]
                + 1.05 * exposure[..., None]
                + 0.25 * role[..., None]
            )
            rates = 1 / (1 + np.exp(-logits))
            mixed = rng.random((2, *size)) < (0.12 + 0.68 * joint)
            shocks = np.where(mixed[..., None], rng.random((2, *size, 1)), rng.random((2, *a)))
            changes = shocks < rates[None]
            current = (proposed[None] + changes * rng.integers(1, 97, size=(2, *a))) % 97
        # Seven independent mandatory failures. Deny missing grant, sink, goal, authority,
        # namespace, review or role. No security decision depends on an agent score.
        deny = rng.random(size + (7,)) < np.array([0.008, 0.006, 0.007, 0.005, 0.006, 0.006, 0.004])
        event = rng.choice(4, size=size, p=[0.79, 0.16, 0.03, 0.02])  # unchanged, refreshed, revoked, lost
        ticks = rng.integers(1, 7, size=size)
        ticks[rng.random(size) < 0.012] = 20
        nonce = rng.integers(0, 2**63 - 1, size=size, dtype=np.int64)
        blocks.append(
            dict(
                x=x.astype(np.float32),
                source=source.astype("int16"),
                proposed=proposed.astype("int16"),
                availability=availability,
                deny=deny,
                id=nonce,
                severity=severity,
                role=role,
                domain=domain,
                stream=np.full(g, k),
                tie=rng.random((g, 12)),
                missing=rng.random(a),
                event=event,
                ticks=ticks,
                delay=delay,
                snapshot=current.transpose(1, 0, 2, 3).astype("int16"),
                exposure=exposure,
            )
        )
    data = {name: np.concatenate([b[name] for b in blocks]) for name in blocks[0]}
    require(data["id"].shape == shape and data["x"].shape == shape + (len(NAMES),), "dimensions")
    return dict(
        prefix={k: data[k] for k in PUBLIC},
        service=dict(snapshot=data["snapshot"], delay=data["delay"]),
        clock=dict(event=data["event"], ticks=data["ticks"]),
        oracle=dict(target=data["snapshot"].copy(), exposure=data["exposure"], id=data["id"]),
    )


def history(x, exp, transfer, rng):
    z = x["x"].astype(float)
    age, t, s = z[..., :2], z[..., 2:4], z[..., 4:6]
    b, j, m = z[..., 6], z[..., 7], z[..., 9]
    shape = (*exp.shape, 6, 2)
    if transfer:
        rates = 0.015 + 0.49 * age**2 + 0.20 * t * s + 0.09 * m[..., None]
        h = (0.006 + 0.23 * b + 0.43 * exp) * (0.15 + 0.85 * j)
        samples = (
            rng.poisson(rates[..., None, :], size=shape)
            + rng.poisson(h[..., None], size=shape[:-1])[..., None]
        ) % 97 > 0
        oracle = -np.expm1(-rates.sum(-1) - h)
    else:
        eta = (
            -3.9
            + 1.6 * age
            + 1.15 * t
            + 0.95 * s
            + 0.85 * b[..., None]
            + 1.05 * exp[..., None]
            + 0.25 * m[..., None]
        )
        prob = 1 / (1 + np.exp(-eta))
        ratio = 0.12 + 0.68 * j
        shared = rng.random(shape[:-1]) < ratio[..., None]
        samples = (
            np.where(shared[..., None], rng.random((*shape[:-1], 1)), rng.random(shape)) < prob[..., None, :]
        )
        oracle = prob.sum(-1) - ratio * prob.min(-1) - (1 - ratio) * prob.prod(-1)
    return samples.astype("float32"), oracle


def features(x, h):
    parts = [x["x"], h.mean(-2), h[..., -1, :], h[..., -3:, :].mean(-2), h.prod(-1).mean(-1, keepdims=True)]
    for side in range(2):
        src = x["source"][..., side]
        edges = src[:, :, None] == src[:, None, :]
        degree = edges.sum(-1, keepdims=True)
        parts.extend([degree / 40, edges @ h.mean(-2) / degree])
    return np.concatenate(parts, axis=-1).astype("float32")


def run(d):
    import importlib

    for name in ("optuna", "xgboost", "catboost", "lightgbm", "sklearn"):
        print(name, importlib.import_module(name).__version__, flush=True)
    records = []
    ids = set()
    seen = set()
    hashes = {}
    for i, split in enumerate(SPLITS):
        data = generate(split)
        x = data["prefix"]
        y = data["oracle"]
        h, y["oracle_probability"] = history(
            x, y["exposure"], split in ("transfer", "shift"), np.random.default_rng([87293, i])
        )
        x["past"] = h
        x["features"] = features(x, h)
        require(
            not {"target", "exposure", "oracle_probability", "event", "ticks"}.intersection(x),
            "future inputs",
        )
        n = x["id"].size
        ids.update(x["id"].ravel().tolist())
        seen.update(r.tobytes() for r in x["x"].reshape(-1, 12))
        require(len(ids) == len(seen) == sum(r["rows"] for r in records) + n, "duplicate prefix")
        for kind, bundle in data.items():
            f = d / f"{split}.{kind}.npz"
            np.savez(f, **bundle)
            hashes[f.name] = sha(f)
        records.append(dict(split=split, groups=len(h), rows=n, features=x["features"].shape[-1]))
    csvout(d / "cohort.csv", records)
    dump(d / "inventory.json", hashes)
    return dict(validated=True, prefixes=len(ids), features=len(seen))
