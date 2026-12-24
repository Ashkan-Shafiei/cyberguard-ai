"""Generate independent work batches and two conditional draws per visible prefix."""

import numpy as np
from cyberguard.common import sha, require, dump, csvout, load
from .pipeline import path, plan

SPLITS = ("train", "calibration", "validation", "test", "transfer")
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
    cfg = plan()
    n = cfg["groups"][split]
    rows = cfg["actions"]
    shape = (n, rows)
    held = split == "transfer"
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


def view(matrix, world):
    require(world in WORLDS, "world")
    return np.stack([matrix[:, int(side == "B"), :, j] for j, side in enumerate(world)], axis=-1)


def read(split, kind):
    require(split in SPLITS and kind in ("prefix", "oracle", "service", "clock"), "data partition")
    d = path("lock")
    f = d / f"{split}.{kind}.npz"
    require(sha(f) == load(d / "inventory.json")[f.name], "cohort drift")
    with np.load(f, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def partition(split):
    return read(split, "prefix")


def training(split):
    require(split in ("train", "calibration", "validation"), "sealed")
    x = partition(split)
    y = read(split, "oracle")
    require(np.array_equal(x["id"], y["id"]), "wrong pairing")
    errors = y["target"][:, 0] != x["proposed"]
    return x, (errors[..., 0].astype(int) + 2 * errors[..., 1]).reshape(-1)


def run(folder):
    hashes = {}
    ids = set()
    features = set()
    sizes = []
    for split in SPLITS:
        dataset = generate(split)
        x = dataset["prefix"]
        n, m = x["id"].shape
        require(
            set(x) == set(PUBLIC)
            and not set(x).intersection({"exposure", "target", "snapshot", "ticks", "event"}),
            "leakage",
        )
        keys = set(x["id"].ravel().tolist())
        require(len(keys) == n * m and ids.isdisjoint(keys), "overlapping group keys")
        ids.update(keys)
        signatures = {r.tobytes() for r in x["x"].reshape(-1, len(NAMES))}
        require(len(signatures) == n * m and features.isdisjoint(signatures), "identical feature vector")
        features.update(signatures)
        require(
            np.isfinite(x["x"]).all() and (dataset["oracle"]["exposure"].sum(1) == m // 2).all(), "balance"
        )
        for kind, obj in dataset.items():
            f = folder / f"{split}.{kind}.npz"
            np.savez(f, **obj)
            hashes[f.name] = sha(f)
        sizes.append(
            dict(
                split=split,
                groups=n,
                actions=n * m,
                exposed=n * m // 2,
                streams=len(np.unique(x["stream"])),
                held_domain=split == "transfer",
                multi=int(x["role"].sum()),
                denied=int(x["deny"].any(-1).sum()),
            )
        )
    dump(folder / "inventory.json", hashes)
    csvout(folder / "cohort.csv", sizes)
    print(sizes, flush=True)
    return dict(
        validated=True,
        prefixes=len(ids),
        unique_features=len(features),
        files=len(hashes),
        group_sizes=plan()["groups"],
    )
