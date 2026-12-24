#!/usr/bin/env bash
#SBATCH --partition=RTX
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:2080_ti:1
#SBATCH --output=logs/cg7-%x-%j.out
# usage: agent.sbatch MODEL CONTEXT CLIENTS OUT [collector arguments]
set -euo pipefail
umask 077
cd /nfs/home/ashkan/projects/cyberguard-ai
[[ "${SLURM_JOB_PARTITION:-}" == RTX && -n "${CUDA_VISIBLE_DEVICES:-}" ]] || exit 70
MODEL=$1; CONTEXT=$2; CLIENTS=$3; OUT=$4; shift 4
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export VLLM_CACHE_ROOT="$PWD/private/v7/cache" OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONFAULTHANDLER=1
if [[ "$OUT" == runs/v7/test* ]]; then private/v7/dojo/bin/python -c "from v7.freeze import check; check()"; fi  # no test data before the freeze
PARSER=hermes; MEMORY=0.90; EXTRA=()
if [[ "$MODEL" == qwen35-* ]]; then  # text only: skips the vision encoder; tight fit in 11 GB
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  PARSER=qwen3_coder; MEMORY=0.95; EXTRA=(--language-model-only --enforce-eager --kv-cache-memory-bytes 1129433908 --max-num-batched-tokens 1024)
fi
GPUS=$(tr ',' '\n' <<< "$CUDA_VISIBLE_DEVICES" | wc -l)  # the submitter asks for two when the model needs them
if (( GPUS > 1 )); then EXTRA+=(--tensor-parallel-size "$GPUS"); fi
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
PORT=$((20000 + SLURM_JOB_ID % 20000)); URL="http://127.0.0.1:$PORT"; LOG="logs/cg7-vllm-$SLURM_JOB_ID.out"
private/v7/vllm/bin/vllm serve "private/v7/models/$MODEL" --served-model-name agent --host 127.0.0.1 --port "$PORT" \
  --dtype half --max-model-len "$CONTEXT" --gpu-memory-utilization "$MEMORY" --max-num-seqs "$CLIENTS" --seed 0 \
  --generation-config vllm --default-chat-template-kwargs '{"enable_thinking": false}' \
  --enable-auto-tool-choice --tool-call-parser "$PARSER" "${EXTRA[@]}" > "$LOG" 2>&1 &
SERVER=$!
trap 'kill "$SERVER" 2>/dev/null || true' EXIT
for _ in $(seq 210); do
  curl -sf "$URL/health" >/dev/null && break
  kill -0 "$SERVER" 2>/dev/null || { echo "server died while loading"; tail -30 "$LOG"; exit 72; }
  sleep 4
done
curl -sf "$URL/health" >/dev/null || { echo "server never became ready"; pkill -ABRT -P "$SERVER" || true; sleep 5; grep -A40 'Fatal Python error' "$LOG" | head -60; exit 73; }
echo "ready after ${SECONDS}s"
mkdir -p "$OUT"
private/v7/dojo/bin/python -m v7.probe "$URL/v1" "$OUT/probe-$SLURM_JOB_ID.json"
[[ -e "$OUT/asked.json" ]] || private/v7/dojo/bin/python -W ignore -m v7.authorize "$URL/v1" "$OUT/asked.json" "$@"
pids=()
for i in $(seq 0 $((CLIENTS - 1))); do
  private/v7/dojo/bin/python -W ignore -m v7.collect --model agent --base-url "$URL/v1" --out "$OUT" \
    --shard "$i" --shards "$CLIENTS" "$@" &
  pids+=($!)
done
code=0; for p in "${pids[@]}"; do wait "$p" || code=74; done
echo "finished after ${SECONDS}s, code $code"
exit $code
