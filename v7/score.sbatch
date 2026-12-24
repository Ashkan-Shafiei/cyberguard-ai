#!/usr/bin/env bash
#SBATCH --partition=RTX
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --gres=gpu:2080_ti:1
#SBATCH --output=logs/cg7-%x-%j.out
# usage: score.sbatch SESSIONS JUDGE OUT
set -euo pipefail
umask 077
cd /nfs/home/ashkan/projects/cyberguard-ai
[[ "${SLURM_JOB_PARTITION:-}" == RTX && -n "${CUDA_VISIBLE_DEVICES:-}" ]] || exit 70
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
private/v7/vllm/bin/python -m v7.scorers "$1" "private/v7/models/$2" "$3"
