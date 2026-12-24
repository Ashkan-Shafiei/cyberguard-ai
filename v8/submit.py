"""Queue the GPU part of V8 behind the pilot, inside the shared cap of 1,440 requested GPU-minutes. Nothing is requeued by
itself: if the node fails during our job, the chain stops instead of loading the node again.

private/v7/dojo/bin/python -m v8.submit PILOT_JOB|none
"""

import os
import subprocess
import sys

from cyberguard.common import ROOT, dump, load, now, require
from v7.submit import CAP, LEDGER

LIVE = 100  # minutes on two GPUs


def sbatch(name, minutes, gpus, script, *args, after=None, how="afterok"):
    jobs = load(LEDGER) if LEDGER.exists() else []
    spent = sum(j["gpu_minutes"] for j in jobs)
    require(spent + minutes * gpus <= CAP, f"budget: {spent} used, {minutes * gpus} asked, cap {CAP}")
    extra = ["--kill-on-invalid-dep=yes", f"--dependency={how}:{after}"] if after else []
    r = subprocess.run(["sbatch", "--parsable", "--no-requeue", f"--time={minutes}", f"--job-name={name}", *extra, script, *args], cwd=ROOT, capture_output=True,
                       text=True, env={k: v for k, v in os.environ.items() if not k.startswith(("SLURM_", "SBATCH_"))})
    require(r.returncode == 0, r.stderr)
    job = r.stdout.strip()
    jobs.append(dict(job=job, name=name, gpu_minutes=minutes * gpus, gpus=gpus, args=list(args), after=after, submitted=now()))
    dump(LEDGER, jobs)
    print(job, name, f"GPU minutes requested so far: {spent + minutes * gpus} of {CAP}")
    return job


def main(pilot):
    lock = sbatch("cg8-lock", 120, 0, "v8/lock.sbatch")
    live = sbatch("cg8-live", LIVE, 2, "v8/live.sbatch", "qwen3-14b", "16384", "4", "runs/v8/live", after=lock if pilot == "none" else f"{pilot}:{lock}")
    sbatch("cg8-finish", 240, 0, "v8/finish.sbatch", after=live, how="afterany")


if __name__ == "__main__":
    main(*sys.argv[1:])
