#!/usr/bin/env bash
#SBATCH --partition=RTX
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=logs/cg8-%x-%j.out
# CPUs only. Runs when the live job has ended, in whatever way. It finishes every step of pipeline.sh that the login node did not
# finish (none, if all went well), grades the live sessions that exist and writes the final report.
set -uo pipefail
umask 077
cd /nfs/home/ashkan/projects/cyberguard-ai
export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
PY="private/v8/env/bin/python -B -W ignore"
private/v7/dojo/bin/python -B -W ignore -m v8.live report runs/v8/live reports/v8/live || echo "no live result"
until [ -f runs/v8/steps/report ]; do
  bash v8/pipeline.sh && break  # says "already running" while the login node is still at work
  if tail -1 runs/v8/status.txt | grep -q STOPPED; then echo "a step failed, see runs/v8/status.txt"; exit 1; fi
  sleep 120
done
$PY -m v8.freeze check && $PY -m v8.report test && echo "final report written"
