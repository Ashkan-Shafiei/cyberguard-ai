"""Submit a GPU job inside the study's budget. Requested minutes count even when a job fails."""

import os
import subprocess
import sys

from cyberguard.common import ROOT, dump, load, now, require

CAP = 1440
GPUS = {"qwen3-14b": 2}  # models too big for one 11 GB card
LEDGER = ROOT / "runs/v7/ledger.json"


def main(minutes, name, *args, after=None):
    """after: job that must succeed first. If it fails, this job cancels itself."""
    minutes = int(minutes)
    cpu = name.startswith("cg7-stage")
    gpus = 0 if cpu else GPUS.get(args[0], 1)
    cost = minutes * gpus
    script = "v7/stage.sbatch" if cpu else "v7/score.sbatch" if name.startswith("cg7-score") else "v7/agent.sbatch"
    extra = [] if cpu else [f"--gres=gpu:2080_ti:{gpus}", f"--cpus-per-task={4 * gpus}"]
    extra += ["--kill-on-invalid-dep=yes", f"--dependency=afterok:{after}"] if after else []
    jobs = load(LEDGER) if LEDGER.exists() else []
    spent = sum(j["gpu_minutes"] for j in jobs)
    require(spent + cost <= CAP, f"budget: {spent} used, {cost} asked, cap {CAP}")
    r = subprocess.run(["sbatch", "--parsable", f"--time={minutes}", f"--job-name={name}", *extra, script, *args],
                       cwd=ROOT, capture_output=True, text=True,
                       env={k: v for k, v in os.environ.items() if not k.startswith(("SLURM_", "SBATCH_"))})  # may run inside a job
    require(r.returncode == 0, r.stderr)
    jobs.append(dict(job=r.stdout.strip(), name=name, gpu_minutes=cost, gpus=gpus, args=args, after=after, submitted=now()))
    dump(LEDGER, jobs)
    print(r.stdout.strip(), f"requested so far: {spent + cost} of {CAP} GPU-minutes")
    return r.stdout.strip()


if __name__ == "__main__":
    main(*sys.argv[1:])
