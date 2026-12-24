# Architecture, V3

![Workflow](../../reports/v3/figures/architecture.png)

The design has one rule: a model can delay an action, and only the authorization gate can release it.

| Part | Trust | Code | What it does |
|---|---|---|---|
| Controller | Trusted | [v3/world.py](../../v3/world.py) | Sets the grant, destination and role |
| Planner, worker | Untrusted | [v3/world.py](../../v3/world.py) | Hand off and propose one action. The planner runs only in multi-agent sessions |
| Monitor | Advisory | [v3/design.py](../../v3/design.py) | Combines four calibrated scores and assigns review slots |
| Gate | Trusted | `Gate` in [v3/world.py](../../v3/world.py) | Applies seven mandatory checks, issues and commits tickets |
| Ledger | Trusted | `Gate.effect` | Holds at most one in-memory receipt per session |
| Oracle | Trusted, evaluation only | `oracle` in [v3/world.py](../../v3/world.py) | Reads the hidden outcome after the gate has acted |

## Gate guarantees

Each of these has a test in [v3/test_v3.py](../../v3/test_v3.py).

- A mandatory denial cannot be overridden by a score, a reviewer or recovery.
- A ticket is bound to one session, one proposal digest and one state version. It works once and expires after four ticks.
- A revoked or lost grant never commits, with or without recovery.
- Recovery issues one fresh ticket, and only while the grant is current.
- A reviewer's confirmation clears a pause. The gate still revalidates before commit.

## Two execution paths

The direct simulator produced the study tables. Job 108767 then replayed every frozen policy decision through LangGraph in an isolated session. All 14,080 outcomes matched, including 1,201 reviews that stopped before the gate. There were 7,645 sessions with a planner and 6,435 without one. The [timing table](../../reports/v3/graph_performance.csv) separates both paths for every policy. It excludes detector inference.

The graph test checks the implementation of the decision and the gate. Its replay uses the same proposals and adds no independent samples. The role perturbation in the separate stress analysis changes a field while holding judge scores fixed.

## Study pipeline

![Pipeline](../../reports/v3/figures/pipeline.png)

[v3/queue.py](../../v3/queue.py) submits one SLURM job at a time and shares a lock with V2. Every job records source hashes, input hashes and output hashes. A later job refuses to start if an earlier output has changed.
