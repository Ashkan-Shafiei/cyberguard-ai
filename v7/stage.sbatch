#!/usr/bin/env bash
#SBATCH --partition=RTX
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --output=logs/cg7-%x-%j.out
# CPU only. usage: stage.sbatch pilot|develop|final [arguments]
set -euo pipefail
umask 077
cd /nfs/home/ashkan/projects/cyberguard-ai
export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
private/v7/dojo/bin/python -B -W ignore -m v7.stage "$@"
