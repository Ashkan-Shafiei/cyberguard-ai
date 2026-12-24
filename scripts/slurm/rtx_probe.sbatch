#!/usr/bin/env bash
#SBATCH --partition=RTX
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --gres=gpu:2080_ti:1
#SBATCH --time=00:10:00
#SBATCH --job-name=cg-probe
#SBATCH --output=logs/cg-probe-%j.out
set -euo pipefail
umask 077
cd /nfs/home/ashkan/projects/cyberguard-ai
[[ "${SLURM_JOB_PARTITION:-}" == RTX && -n "${SLURM_JOB_ID:-}" ]] || exit 70
[[ -n "${CUDA_VISIBLE_DEVICES:-}" ]] || exit 71
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export CUDA_CACHE_PATH="$PWD/runs/.cuda-cache" HF_HOME="$PWD/private/hf"
exec .venv/bin/python -B scripts/slurm/check_rtx.py "$1" "$2"
