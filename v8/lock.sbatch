#!/usr/bin/env bash
#SBATCH --partition=RTX
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=logs/cg8-%x-%j.out
# CPUs only. The live job may start only after this one: it makes sure that the rules are locked. Usually the login node has done
# that already; if it was interrupted, the missing steps up to the lock are run here.
set -uo pipefail
umask 077
cd /nfs/home/ashkan/projects/cyberguard-ai
export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
until [ -f runs/v8/steps/freeze ]; do
  bash v8/pipeline.sh lock && break  # says "already running" while the login node is still at work
  if tail -1 runs/v8/status.txt | grep -q STOPPED; then echo "a step failed, see runs/v8/status.txt"; exit 1; fi
  sleep 60
done
private/v8/env/bin/python -B -m v8.freeze check
