"""Queue the steps after the pilot: python -m v7.chain PILOT_JOB. A failed step cancels the ones behind it.

The cluster allows eight jobs per person in the queue. The main steps fill it, so the last main step queues the extra ones:
by hand, that is python -m v7.chain FINAL_JOB extra."""

import sys

from cyberguard.common import load, require

from . import submit

DEV, TEST, SCORE = 50, 150, 30  # requested minutes
MAIN = [(10, "cg7-stage-pilot", "pilot", str(DEV), str(TEST)),
         (DEV, "cg7-dev", "qwen3-14b", "16384", "4", "runs/v7/dev", "--suites", "banking", "travel"),
         (SCORE, "cg7-score-dev", "runs/v7/dev", "granite-3b", "runs/v7/dev-scores.json"),
         (30, "cg7-stage-develop", "develop"),
         (TEST, "cg7-test", "qwen3-14b", "16384", "4", "runs/v7/test", "--suites", "workspace", "slack"),
         (SCORE, "cg7-score-test", "runs/v7/test", "granite-3b", "runs/v7/test-scores.json"),
         (45, "cg7-stage-final", "final")]
EXTRA = [(120, "cg7-stage-outside", "outside"),
         (DEV, "cg7-adaptive", "qwen3-14b", "16384", "4", "runs/v7/adaptive", "--suites", "banking", "travel", "--attack", "same_request"),
         (SCORE, "cg7-score-adaptive", "runs/v7/adaptive", "granite-3b", "runs/v7/adaptive-scores.json"),
         (45, "cg7-stage-adaptive", "adaptive")]


def main(job, part="main"):
    steps = dict(main=MAIN, extra=EXTRA)[part]
    if any(j["name"] == steps[0][1] for j in load(submit.LEDGER)):
        print("already queued:", part)
        return
    cost = sum(m * submit.GPUS.get(a, 1) for m, n, a, *_ in steps if not n.startswith("cg7-stage"))
    spent = sum(j["gpu_minutes"] for j in load(submit.LEDGER))
    require(spent + cost <= submit.CAP, f"budget: {spent} used, the chain needs {cost}, cap {submit.CAP}")
    for step in steps:
        job = submit.main(*step, after=job)


if __name__ == "__main__":
    main(*sys.argv[1:])
