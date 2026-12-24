# Odin operations


## The scheduler contract

Run `.venv/bin/python -B run.py odin` from `/nfs/home/ashkan/projects/cyberguard-ai` on the login host. Mode 700, the correct repository root, an ignored private directory and CPython 3.12 are checked. SLURM work is restricted to RTX. The launcher queries sinfo, checks association limits where exposed, validates Bash syntax and runs the scheduler's test-only check when available. Cluster policy remains authoritative. Never treat a free-GPU count in an old screenshot as a reservation.

| Order | Worker | Resource ceiling | Purpose |
|---|---|---|---|
| 1 | cpu.sbatch | 2 CPUs, 8 GiB, 30 min, no GPU | Full offline pipeline, tests, replica and approved imports |
| 2 | rtx_probe.sbatch | 1 GPU, 2 CPUs, 8 GiB, 10 min | Driver, actual 2080 Ti, compute capability 7.5 and tiny device operation |
| 3 | rtx_pilot.sbatch | 1 GPU, 2 CPUs, 16 GiB, 20 min | Training subset, CPU parity and optional model timing |
| 4 | rtx_eval.sbatch | 1 GPU, 2 CPUs, 8 GiB, 15 min | CUDA distance matrices, five-neighbour anomaly test and exact CPU parity |
| 5 | rtx_models.sbatch | 1 GPU, 2 CPUs, 24 GiB, 120 min | Optional sequential FP16 actor and judge after a successful pilot |

All requests use a single node. The GPU identifier is typed as `gpu:2080_ti:1`. No submitting a job inside a job. Do not execute batch files manually. The caller runs with umask 077. No stage edits global shell configuration. Logs are local and ignored. Standard GPU stages request at most 45 GPU-minutes without model evaluation and 165 with it. The launcher caps requested GPU minutes at 480 including retries. These are scheduling ceilings, excluding queue delay. They are planning constraints, with no guarantee of allocation.

The helper polls one job at a time every 20 seconds. A durable run state, plus a single launcher lock, guards duplicate submissions. It expects a successful terminal job state, zero exit and valid receipt. squeue is checked before submission and when polling. sacct supplies terminal status with scontrol as a fallback. Once the launcher exits, queued jobs remain under SLURM control. Subsequent stages start only when the launcher is running. Use an existing permitted persistent terminal if available.

## Operator commands

```bash
.venv/bin/python -B run.py plan
.venv/bin/python -B run.py status
squeue --me
.venv/bin/python -B run.py odin
```

Use `odin --once` to submit or reconcile once and return. For an explicitly failed job, inspect its private log and determine the cause before `odin --retry`. The retry retains the cumulative time budget. If the optional model stage was blocked by missing weights, install approved assets as described in models.md and use `odin --retry`. This repeats the pilot and reuses accepted CPU and CUDA evidence. It does not silently repeat a successful evaluation.

If a submission lost its job ID or scheduler accounting is missing, keep the state file. Inspect `squeue --me` and the accounting entries for the exact cg- name, submit time and run folder. Never submit another copy on uncertainty. Ask the scheduler administrator for confirmation when required. For a confirmed job with a lost ID, back up the state under private/ and restore only the matching ID as a string in the active jobs record before continuing. For a confirmed rejection, preserve the job record, set its status to REJECTED, failed to the stage and active to null before using --retry. Never erase the requested GPU minutes. A persistent task on another project using cg- job names can conservatively block submission.

Changed source code invalidates a run digest. Wait for any jobs to finish and preserve the original outputs. If the current code differs, resume with the original code or start a separate, explicitly budgeted study after reviewing prior spending. Do not bypass the cap by deleting run state. Site constraints, unknown grants or a GPU mismatch stop the affected work. No alternate partition is chosen.

## Reading the evidence

`runs/odin/reports/run_state.json` retains the active job, accepted stage paths, job IDs, statuses and requested minutes. The preflight receipt records visible limits. The CPU stage contains `reports/phase_0`, `study`, `replica`, optional `graph` and `external.json`. Each completed GPU stage provides a `receipt.json`. Check the eval receipt's CPU parity and gated vs shadow metrics. Monitor-only millisecond estimates in the CPU study are distinct from synchronized kernel times in the GPU receipt. Physical allocation and real timings require an Odin run.

References include [sbatch options](https://slurm.schedmd.com/sbatch.html), [GRES](https://slurm.schedmd.com/gres.html), [sacct](https://slurm.schedmd.com/sacct.html) and the [CUDA Driver API](https://docs.nvidia.com/cuda/cuda-driver-api/). Compare live site behavior with the installed SLURM version.
