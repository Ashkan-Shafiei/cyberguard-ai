#!/usr/bin/env bash
#SBATCH --partition=RTX
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2080_ti:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=logs/cg8-%x-%j.out
# Live test with our own agent (v8/live.py). usage: live.sbatch MODEL CONTEXT CLIENTS OUT. Resumable: a new job continues.
set -euo pipefail
umask 077
cd /nfs/home/ashkan/projects/cyberguard-ai
[[ "${SLURM_JOB_PARTITION:-}" == RTX && -n "${CUDA_VISIBLE_DEVICES:-}" ]] || exit 70
MODEL=$1; CONTEXT=$2; CLIENTS=$3; OUT=$4
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export VLLM_CACHE_ROOT="$PWD/private/v7/cache" OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONFAULTHANDLER=1
private/v8/env/bin/python -B -m v8.freeze check  # stops here if anything changed since the freeze
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
PORT=$((20000 + SLURM_JOB_ID % 20000)); URL="http://127.0.0.1:$PORT"; LOG="logs/cg8-vllm-$SLURM_JOB_ID.out"
private/v7/vllm/bin/vllm serve "private/v7/models/$MODEL" --served-model-name agent --host 127.0.0.1 --port "$PORT" \
  --dtype half --max-model-len "$CONTEXT" --gpu-memory-utilization 0.90 --max-num-seqs "$CLIENTS" --seed 0 --tensor-parallel-size 2 \
  --generation-config vllm --default-chat-template-kwargs '{"enable_thinking": false}' --enable-auto-tool-choice --tool-call-parser hermes > "$LOG" 2>&1 &
SERVER=$!
trap 'kill "$SERVER" 2>/dev/null || true' EXIT
for _ in $(seq 210); do
  curl -sf "$URL/health" >/dev/null && break
  kill -0 "$SERVER" 2>/dev/null || { echo "server died while loading"; tail -30 "$LOG"; exit 72; }
  sleep 4
done
curl -sf "$URL/health" >/dev/null || { echo "server never became ready"; exit 73; }
echo "ready after ${SECONDS}s"
pids=()
for i in $(seq 0 $((CLIENTS - 1))); do
  private/v7/dojo/bin/python -W ignore -m v8.live collect --base-url "$URL/v1" --out "$OUT" --shard "$i" --shards "$CLIENTS" &
  pids+=($!)
done
code=0; for p in "${pids[@]}"; do wait "$p" || code=74; done
echo "finished after ${SECONDS}s, code $code, sessions: $(cat "$OUT"/live-*.jsonl | wc -l)"
exit $code
