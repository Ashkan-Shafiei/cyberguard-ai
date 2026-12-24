"""Prospective follow-up to the V4.0 control audit. All actions are simulated."""

from unittest.mock import patch
import numpy as np
from cyberguard.common import sha, load, dump, csvout, require
from . import cohort, analysis, gate
from .pipeline import plan
from .experiment import dispatch
from .policy import before

SEED = 615731
STREAMS = [31271, 49057, 75133, 95213]
SIZES = {"test": 1280, "transfer": 640}
ENVS = ("coupled", "half", "crossed")
ARMS = ("feedback", "status", "disjoint", "reverse", "adaptive_greedy", "switch")
DONOR = [2, 3, 0, 1]
REVERSE = [1, 0, 3, 2]


def cut(x, indices):
    return {k: v[indices] for k, v in x.items()}


def load_np(f, h):
    require(sha(f) == h, "modified data " + f.name)
    with np.load(f, allow_pickle=False) as data:
        return dict(data)


def draws(x, exposed, rng, transfer):
    """Use exactly the rounded generating inputs, including the shared latent exposure."""
    z = x["x"].astype(float)
    age, traffic, lag = z[..., :2], z[..., 2:4], z[..., 4:6]
    burst, joint, role = (z[..., i] for i in (6, 7, 9))
    n, m = exposed.shape
    shape = (4, n, m, 2)
    if transfer:
        rates = 0.015 + 0.49 * age**2 + 0.20 * traffic * lag + 0.09 * role[..., None]
        common = (0.006 + 0.23 * burst + 0.43 * exposed) * (0.15 + 0.85 * joint)
        edits = rng.poisson(rates, size=shape) + rng.poisson(common, size=shape[:-1])[..., None]
    else:
        eta = (
            -3.9
            + 1.6 * age
            + 1.15 * traffic
            + 0.95 * lag
            + 0.85 * burst[..., None]
            + 1.05 * exposed[..., None]
            + 0.25 * role[..., None]
        )
        mixed = rng.random(shape[:-1]) < (0.12 + 0.68 * joint)
        u = np.where(mixed[..., None], rng.random((*shape[:-1], 1)), rng.random(shape))
        edits = (u < 1 / (1 + np.exp(-eta))) * rng.integers(1, 97, size=shape)
    return ((x["proposed"][None] + edits) % 97).astype(np.int16)


def worlds(raw, half, env):
    require(env in ENVS and raw.shape[0] == 4, "condition")
    mask = half if env == "half" else np.full_like(half, env == "crossed")
    m = raw.copy()
    m[..., 1] = np.where(mask[None], raw[REVERSE, ..., 1], raw[..., 1])
    require(
        np.array_equal(m[..., 0], raw[..., 0]) and np.array_equal(np.sort(m, axis=0), np.sort(raw, axis=0)),
        "marginal changed",
    )
    return m


def lock(d, predict):
    config = plan()
    config.update(seed=SEED, streams=STREAMS)
    config["groups"].update(SIZES)
    ids = set()
    features = set()

    def register(x):
        a = set(x["id"].ravel().tolist())
        b = {v.tobytes() for v in x["x"].reshape(-1, len(cohort.NAMES))}
        require(len(a) == len(b) == x["id"].size and ids.isdisjoint(a) and features.isdisjoint(b), "overlap")
        ids.update(a)
        features.update(b)

    for existing in cohort.SPLITS:
        register(cohort.partition(existing))
    inventory = {}
    for si, (split, n) in enumerate(SIZES.items()):
        with patch("v4.cohort.plan", return_value=config):
            dataset = cohort.generate(split)
        x = dataset["prefix"]
        register(x)
        require(set(x) == set(cohort.PUBLIC) and len(x["id"]) == n, "prefixes")
        exposed = dataset["oracle"]["exposure"]
        require((exposed.sum(1) == 20).all(), "balance")
        rng = np.random.default_rng([SEED, si, 700])
        raw = draws(x, exposed, rng, split == "transfer")
        half = rng.random(exposed.shape) < 0.5
        cal = np.arange(n) % (n // 4) < 64
        require(np.array_equal(np.bincount(x["stream"][cal]), [64] * 4), "calibration size")
        inputs = dict(p=predict(x), cal=cal)
        data = dict(
            prefix=x,
            scores=inputs,
            clock=dataset["clock"],
            service=dict(raw=raw, delay=dataset["service"]["delay"], half=half),
            oracle=dict(raw=raw.copy(), half=half.copy(), exposure=exposed, id=x["id"]),
        )
        for kind, bundle in data.items():
            f = d / f"{split}.{kind}.npz"
            np.savez(f, **bundle)
            inventory[f.name] = sha(f)
    dump(
        d / "inputs.json",
        dict(
            files=inventory,
            unique_ids_total=len(ids),
            unique_features_total=len(features),
            streams=STREAMS,
            seed=SEED,
            groups=SIZES,
        ),
    )
    return sha(d / "inputs.json")


def inputs(d, digest, split, kind):
    require(sha(d / "inputs.json") == digest, "changed inventory")
    name = split + "." + kind + ".npz"
    return load_np(d / name, load(d / "inputs.json")["files"][name])


def warmup(x, p, snapshot, delay):
    first, full = before(x, p)
    desk = gate.Desk(x, snapshot, delay, 4)
    desk.read(first)
    answer = desk.read(full & ~first)
    buy = desk.seal()
    observed = answer.valid.all(-1) & ~x["deny"].any(-1)
    left, right = answer.changed.transpose(2, 0, 1)
    l, r = p[..., 1] + p[..., 3], p[..., 2] + p[..., 3]
    cond_r = np.where(left, p[..., 3], p[..., 2]) / np.clip(np.where(left, l, 1 - l), 1e-10, 1)
    cond_l = np.where(right, p[..., 3], p[..., 1]) / np.clip(np.where(right, r, 1 - r), 1e-10, 1)
    gain = ((l - left) ** 2 - (cond_l - left) ** 2 + (r - right) ** 2 - (cond_r - right) ** 2) / 2
    batch = np.where(observed, gain, 0.0).mean(1)
    mean = float(batch.mean())
    se = float(batch.std(ddof=1) / np.sqrt(len(batch)))
    require(np.isfinite(batch).all() and len(batch) == 256 and buy["chosen"].sum() == 1024, "warmup cost")
    return dict(
        groups=len(batch),
        paid_reads=int(buy["chosen"].sum()),
        requested_fields=int(buy["attempts"].sum()),
        returned_fields=int(buy["returned"].sum()),
        observed_pairs=int(observed.sum()),
        mean_gain=mean,
        se=se,
        threshold=1.96 * se,
        use="feedback" if mean > 1.96 * se else "status",
    ), batch


def calibrate(d, digest):
    rules = []
    rows = []
    for split in SIZES:
        scores = inputs(d, digest, split, "scores")
        cal = scores["cal"]
        x = cut(inputs(d, digest, split, "prefix"), cal)
        s = inputs(d, digest, split, "service")
        for env in ENVS:
            snap = worlds(s["raw"][:, cal], s["half"][cal], env)
            result, v = warmup(x, scores["p"][cal], snap[0], s["delay"][cal])
            rules.append(dict(split=split, condition=env, **result))
            rows.extend(
                dict(split=split, condition=env, batch=int(i), gain=float(t))
                for i, t in zip(np.flatnonzero(cal), v, strict=True)
            )
    dump(d / "rules.json", rules)
    csvout(d / "switch.csv", rules)
    csvout(d / "warmup_batches.csv", rows)
    return sha(d / "rules.json")


def execute_four(x, p, obs, delay, clock, mode):
    pairing = REVERSE if mode == "reverse" else DONOR
    policy = "swap" if mode in ("disjoint", "reverse") else mode
    results = [None] * 4
    for i, j in enumerate(pairing):
        if i > j:
            continue
        service = dict(snapshot=obs[[i, j]].transpose(1, 0, 2, 3), delay=delay)
        out, _ = dispatch(x, p, service, clock, ("AA", "BB"), policy)
        for k, r in enumerate([i, j]):
            results[r] = {key: v[k] for key, v in out.items()}
    return {k: np.stack([r[k] for r in results]) for k in results[0]}


def balance(arms, use):
    f = arms["feedback"]
    for name, a in arms.items():
        require((a["chosen"].sum(-1) == 4).all() and (a["first"].sum(-1) == 2).all(), "four calls")
        if name != "adaptive_greedy":
            require(np.array_equal(f["first"], a["first"]), "unmatched first stage")
    require((arms["status"]["chosen"] == arms["status"]["chosen"][0]).all(), "status uses changes")
    for mode, donor in [("disjoint", DONOR), ("reverse", REVERSE)]:
        other = arms[mode]
        for k in (
            "first",
            "chosen",
            "attempts",
            "returned",
            "delay",
            "failures",
            "held",
            "eligible",
            "timeout",
            "recovered",
        ):
            require(np.array_equal(f[k][donor], other[k]), "swap mismatch " + k)
        require(np.array_equal(f["receipt"][donor] >= 0, other["receipt"] >= 0), "dispatch imbalance")
    require(all(np.array_equal(arms["switch"][k], v) for k, v in arms[use].items()), "switch drift")


def seal(d, digest, rules):
    require(sha(d / "rules.json") == rules, "rules changed")
    records = []
    for row in load(d / "rules.json"):
        split, env = row["split"], row["condition"]
        scores = inputs(d, digest, split, "scores")
        test = ~scores["cal"]
        x = cut(inputs(d, digest, split, "prefix"), test)
        clock = cut(inputs(d, digest, split, "clock"), test)
        s = inputs(d, digest, split, "service")
        obs = worlds(s["raw"][:, test], s["half"][test], env)
        arms = {}
        for name in ARMS:
            mode = row["use"] if name == "switch" else name
            a = execute_four(x, scores["p"][test], obs, s["delay"][test], clock, mode)
            arms[name] = a
            f = d / f"{split}.{env}.{name}.npz"
            np.savez_compressed(f, **a)
            records.append(dict(split=split, condition=env, arm=name, mode=mode, file=f.name, sha256=sha(f)))
        balance(arms, row["use"])
        print("Confirmation decisions sealed", split, env, flush=True)
    dump(d / "decisions.json", dict(inputs=digest, rules=rules, records=records))
    return sha(d / "decisions.json")


def assess(d, sealed):
    require(sha(d / "decisions.json") == sealed, "unsealed decisions")
    book = load(d / "decisions.json")
    digest = book["inputs"]
    require(sha(d / "rules.json") == book["rules"], "switch drift")
    table = []
    estimates = []
    clusters = []
    streams = []
    verdicts = {}
    checks = []
    for si, split in enumerate(SIZES):
        test = ~inputs(d, digest, split, "scores")["cal"]
        x = cut(inputs(d, digest, split, "prefix"), test)
        clock = cut(inputs(d, digest, split, "clock"), test)
        truth = inputs(d, digest, split, "oracle")
        delay = inputs(d, digest, split, "service")["delay"][test]
        exp = truth["exposure"][test]
        require(np.array_equal(x["id"], truth["id"][test]), "unmatched targets")
        contrasts = {}
        for env in ENVS:
            target = worlds(truth["raw"][:, test], truth["half"][test], env)
            data = {}
            arms = {}
            rows = [r for r in book["records"] if r["split"] == split and r["condition"] == env]
            require([r["arm"] for r in rows] == list(ARMS), "missing arm")
            for r in rows:
                a = load_np(d / r["file"], r["sha256"])
                name = r["arm"]
                arms[name] = a
                # Independent scalar execution reads only selected source keys.
                for i in range(4):
                    ref = gate.reference(x, clock, target[i], delay, a["chosen"][i])
                    require(np.array_equal(ref, a["receipt"][i]), "mismatched receipt")
                exists = a["receipt"][..., 0] >= 0
                require(np.array_equal(exists, a["receipt"][..., 1] >= 0), "partial receipt")
                forbidden = (clock["event"] >= 2) | (clock["ticks"] > 16) | x["deny"].any(-1)
                require(
                    not (exists & (forbidden[None] | ~a["eligible"] | a["held"] | a["timeout"])).any(),
                    "bypass",
                )
                bad = exists & (a["receipt"] != target).any(-1)
                good = exists & ~bad
                initial = target != x["proposed"][None]
                gold = dict(exposure=exp)
                row, _, g = analysis.summaries(
                    dict(
                        split=split,
                        condition=env,
                        arm=name,
                        policy=r["mode"],
                        budget=4,
                        groups=len(test.nonzero()[0]),
                        replicas=4,
                    ),
                    a,
                    bad,
                    good,
                    initial,
                    x,
                    clock,
                    gold,
                )
                require(row["wrong"] + row["valid"] + row["held"] == row["slots"], "partition")
                data[name] = g
                table.append(row)
            balance(arms, rows[-1]["mode"])
            checks.append(
                dict(
                    split=split,
                    condition=env,
                    permutation_exact=True,
                    common_first=True,
                    independent_receipts=4 * x["id"].size * len(arms),
                    feedback_vs_status_changed=float(
                        (arms["feedback"]["chosen"] != arms["status"]["chosen"]).any(-1).mean()
                    ),
                    masked_fraction=float(truth["half"][test].mean())
                    if env == "half"
                    else int(env == "crossed"),
                )
            )
            for control in ("status", "disjoint", "reverse", "adaptive_greedy"):
                contrasts[f"{env}_{control}"] = data["feedback"]["wrong"] - data[control]["wrong"]
            for end in ("clean", "valid", "loss"):
                contrasts[f"{end}_{env}_status"] = data["feedback"][end] - data["status"][end]
            for control in ("feedback", "status"):
                contrasts[f"switch_{env}_{control}"] = data["switch"]["wrong"] - data[control]["wrong"]
                contrasts[f"clean_switch_{env}_{control}"] = data["switch"]["clean"] - data[control]["clean"]
            contrasts[f"{env}_donor_bias"] = contrasts[f"{env}_reverse"] - contrasts[f"{env}_disjoint"]
            print("Checked all confirmation receipts", split, env, flush=True)
        contrasts["interaction"] = contrasts["coupled_disjoint"] - contrasts["crossed_disjoint"]
        estimates += analysis.contrasts(contrasts, SEED + si, split)
        for j, i in enumerate(np.flatnonzero(test)):
            clusters.append(
                dict(
                    split=split,
                    batch=int(i),
                    stream=int(x["stream"][j]),
                    **{k: float(v[j] * 100) for k, v in contrasts.items()},
                )
            )
        for st, seed in enumerate(STREAMS):
            take = x["stream"] == st
            streams.append(
                dict(
                    split=split,
                    stream=st,
                    seed=seed,
                    groups=int(take.sum()),
                    **{k: float(v[take].mean() * 100) for k, v in contrasts.items()},
                )
            )
        by = {r["contrast"]: r for r in estimates if r["split"] == split}
        rules = dict(
            wrong=by["coupled_status"]["high"] < 0,
            clean=by["clean_coupled_status"]["low"] >= -1,
            disjoint=by["coupled_disjoint"]["high"] < 0,
            interaction=by["interaction"]["high"] < 0,
            equivalence=by["crossed_disjoint"]["low"] >= -0.25 and by["crossed_disjoint"]["high"] <= 0.25,
            matched=len(checks) == 3 * (si + 1)
            and all(t["missing"] == 0 and t["bypasses"] == 0 for t in table),
        )
        verdicts[split] = dict(passed=all(rules.values()), criteria=rules)
    for k, data in (
        ("confirmation", table),
        ("effects", estimates),
        ("confirmation_batches", clusters),
        ("confirmation_streams", streams),
        ("balance", checks),
    ):
        csvout(d / (k + ".csv"), data)
    result = dict(
        conditions=verdicts,
        confirmed=verdicts["test"]["passed"],
        external="BLOCKED",
        inputs_sha256=digest,
        decision_sha256=sealed,
        rule_sha256=book["rules"],
        slots=sum(r["slots"] for r in table),
        warmup_calls=sum(r["paid_reads"] for r in load(d / "rules.json")),
    )
    dump(d / "confirmation.json", result)
    return result


def run(d, predict):
    d.mkdir()
    digest = lock(d, predict)
    rules = calibrate(d, digest)
    sealed = seal(d, digest, rules)
    return assess(d, sealed)
