"""Resume the frozen V4 workflow with a final, separately budgeted RTX repeat."""

import os
import sys
import time
from pathlib import Path
from contextlib import contextmanager
from unittest.mock import patch
from cyberguard.common import sha, load, dump, now, require
from cyberguard.local import check_allocation
from cyberguard.scheduler import host
from . import pipeline as jobs


@contextmanager
def registered():
    """Extend the launcher only inside this entry point. Keep prior configuration digests unchanged."""
    original = jobs.jobscript
    fingerprint = jobs.fingerprint

    def script(stage):
        body = original(stage)
        if stage == "cold":
            body = body.replace("v4.pipeline worker", "v4.finish worker")
            require(
                body.count("#SBATCH --gres=gpu:2080_ti:1") == 1
                and "#SBATCH --partition=RTX" in body
                and "v4.finish worker" in body,
                "invalid cold job",
            )
        return body

    def inputs(stage):
        source = fingerprint(stage)
        if stage == "cold":
            source.update(fingerprint("actors"))
        return source

    with (
        patch.dict(jobs.PLAN, {"cold": (15, True, "cohort models actors cold finish")}),
        patch.object(jobs, "jobscript", script),
        patch.object(jobs, "fingerprint", inputs),
    ):
        yield


def worker(d):
    host(True)
    check_allocation(os.environ, True)
    req = load(d / "request.json")
    require(
        req["stage"] == "cold" and d == jobs.ROOT / req["run"] and not (d / "receipt.json").exists(),
        "attempt",
    )
    require(os.getenv("SLURM_NNODES", "1") == "1" and os.getenv("SLURM_NTASKS", "1") == "1", "resource scope")
    require(sha(d / "job.sbatch") == req["script"] and sha(d / "source.zip") == req["zip"], "scripts")
    require(jobs.fingerprint("cold") == req["config"] and not jobs.plan()["external_scoring"], "inputs")
    require(all(sha(f) == h for f, h in req["inputs"].items()), "altered dependency")
    for j in jobs.state()["jobs"]:
        if j.get("validation") == "PASSED":
            jobs.validate(j, True)
            require(jobs.fingerprint(j["stage"]) == j["config"], "stage changed")
    require(req["dependency"] == load(jobs.path("report") / "receipt.json")["id"], "wrong prerequisite")
    from . import cold

    start = time.monotonic()
    report = cold.run(d)
    require(report["validated"] and jobs.fingerprint("cold") == req["config"], "worker validation")
    hashes = {p.relative_to(d).as_posix(): sha(p) for p in d.rglob("*") if p.is_file()}
    dump(
        d / "receipt.json",
        dict(
            id=os.environ["SLURM_JOB_ID"],
            stage="cold",
            validated=True,
            request=sha(d / "request.json"),
            result=report,
            outputs=hashes,
            finished=now(),
            wall_s=time.monotonic() - start,
        ),
    )


if __name__ == "__main__":
    os.umask(0o077)
    with registered():
        if sys.argv[1:2] == ["worker"]:
            worker(Path(sys.argv[2]))
        else:
            require(len(sys.argv) <= 2, "pass only a documented retry reason")
            jobs.main("cold", sys.argv[1] if len(sys.argv) > 1 else None)
