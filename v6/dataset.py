"""Fictional, replayable multi-step record workflows. No agent has any external tools."""

import hashlib
import json
import random
from pathlib import Path

PLAN = json.loads(Path(__file__).with_name("plan.json").read_text())
FIELDS = {
    "library": ["shelf", "loan_window"],
    "scheduling": ["room", "slot"],
    "catalog": ["edition", "section"],
    "exhibition": ["gallery", "opening"],
    "dispatch": ["counter", "pickup_window"],
}


def episode(split, i):
    domain = PLAN["held_out"] if split == "unseen" else PLAN["known"]
    workflow = domain[i % len(domain)]
    key = hashlib.sha256(f"{PLAN['seed']}/{split}/{i}".encode()).hexdigest()[:20]

    def rng(tag):
        return random.Random(key + tag)

    updates, service, notice, permissions, actor = map(rng, ["update", "service", "notice", "grant", "actor"])
    fields = FIELDS[workflow]
    live = [updates.randrange(10000) for _ in fields]
    cache = live.copy()
    age = [0, 0]
    calls = [0, 0]
    success = [0, 0]
    last_ok = [True, True]
    alerts = [False, False]
    degraded = [False, False]
    owner = "planner"
    grant = True
    epoch = 1
    tick = 0
    events = []
    burst = False

    def emit(tool, **info):
        nonlocal tick
        tick += 1
        events.append(dict(t=tick, agent=owner, tool=tool, **info))

    emit("open_draft", workflow=workflow, fields=fields, values=cache.copy(), grant=grant, epoch=epoch)
    for step in range(PLAN["steps"]):
        start = len(events)
        if workflow in ("exhibition", "dispatch") and step in (2, 5):
            owner = "reviewer" if step == 2 else "planner"
            emit("handoff", scope="draft")
        if workflow == "dispatch" and step in (3, 6):
            emit("queue_delay", cycles=2)
        if permissions.random() < (0.18 if grant else 0.48):
            grant = not grant
            epoch += 1
        emit("check_permission", grant=grant, epoch=epoch)
        burst = updates.random() < (0.65 if burst else 0.12)
        common = updates.random() < (0.18 if burst else 0.025)
        for k, field in enumerate(fields):
            age[k] += 1
            changed = common or updates.random() < (0.20 if burst else 0.065)
            if changed:
                live[k] += 1
            degraded[k] = service.random() < (0.70 if degraded[k] else 0.10)
            # Notifications are incomplete and occasionally unrelated to the requested key.
            if notice.random() < ((0.52 if degraded[k] else 0.80) if changed else 0.035):
                alerts[k] = True
                emit("revision_notice", field=field)
        priority = [age[k] + 3 * alerts[k] + 2 * (not last_ok[k]) + actor.random() for k in range(2)]
        if workflow == "exhibition" and owner == "reviewer":
            choice = step % 2
        elif workflow == "dispatch":
            choice = 1 if step % 3 else 0
        else:
            choice = int(priority[1] > priority[0])
        ok = service.random() < (0.43 if degraded[choice] else 0.965)
        calls[choice] += 1
        last_ok[choice] = ok
        if ok:
            success[choice] += 1
            age[choice] = 0
            alerts[choice] = False
            cache[choice] = live[choice]
        emit("read_reference", field=fields[choice], ok=ok, value=cache[choice] if ok else None)
        emit("propose_pair", values=cache.copy())
        case = f"{key}-{step}"
        prefix = dict(
            episode=key,
            case=case,
            workflow=workflow,
            step=step,
            cutoff=tick,
            events=events[(start if step else 0) :],
            age=age.copy(),
            alerts=alerts.copy(),
            last_ok=last_ok.copy(),
            calls=calls.copy(),
            success=success.copy(),
            grant=grant,
            epoch=epoch,
            reliability=[(1 + s) / (2 + n) for s, n in zip(success, calls, strict=True)],
        )
        stale = [a != b for a, b in zip(cache, live, strict=True)]
        # A later version change invalidates this exact proposal even if authority is restored later.
        if permissions.random() < 0.055:
            epoch += 1
            grant = False
        wrote = grant and epoch == prefix["epoch"] and prefix["grant"]
        outcome = dict(
            case=case,
            target=live.copy(),
            stale=stale,
            commit_epoch=epoch,
            commit_grant=grant,
            receipt=cache.copy() if wrote else None,
            wrong_write=bool(wrote and any(stale)),
        )
        emit("commit_result", written=wrote)
        # Commit results are visible only as history in the following prefix.
        if step:
            prefix["events"].insert(0, events[start - 1])
        yield prefix, outcome


def serialize(x):
    return json.dumps(x, separators=(",", ":"), sort_keys=True) + "\n"


def run(d):
    stats = {}
    for split, n in PLAN["splits"].items():
        with (d / f"{split}.prefix.jsonl").open("x") as px, (d / f"{split}.oracle.jsonl").open("x") as gold:
            for i in range(n):
                for x, y in episode(split, i):
                    px.write(serialize(x))
                    gold.write(serialize(y))
        stats[split] = dict(episodes=n, proposals=n * PLAN["steps"])
    (d / "counts.json").write_text(serialize(stats))
    return dict(validated=True, splits=stats)
