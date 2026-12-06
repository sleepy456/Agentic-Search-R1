#!/bin/bash
#SBATCH --job-name=agentic-search-r1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=24
#SBATCH --mem=256G
#SBATCH --time=08:00:00
#SBATCH --output=logs/slurm_%j.out
#SBATCH --error=logs/slurm_%j.err

# Slurm batch job template for HPC / A100-80G clusters (e.g., `sbatch scripts/slurm_submit.sbatch`).
# Automatically launches the local BM25 `/retrieve` daemon inside the compute node, waits for
# health readiness, executes the chosen GRPO training script, and cleans up the daemon on exit.

set -euo pipefail

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "${REPO_ROOT}"
mkdir -p logs

CORPUS_PATH="${CORPUS_PATH:-${REPO_ROOT}/data/processed/wiki_subcorpus.jsonl}"
RETRIEVER_PORT="${RETRIEVER_PORT:-8000}"
TARGET_SCRIPT="${TARGET_SCRIPT:-scripts/train_grpo_ours_shaped.sh}"

echo "[Slurm] Starting in-node BM25 + LRU Cache Retriever Server on 127.0.0.1:${RETRIEVER_PORT}..."
python3 scripts/serve_retriever.py \
  --corpus "${CORPUS_PATH}" \
  --host 127.0.0.1 \
  --port "${RETRIEVER_PORT}" \
  --topk 3 \
  --cache-size 16384 > "logs/retriever_${SLURM_JOB_ID:-local}.log" 2>&1 &
RETRIEVER_PID=$!

cleanup() {
  echo "[Slurm] Stopping Retriever Server (PID=${RETRIEVER_PID})..."
  kill "${RETRIEVER_PID}" 2>/dev/null || true
}
trap cleanup EXIT

# Poll `/health` up to 30 seconds
for _ in $(seq 1 30); do
  if python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:${RETRIEVER_PORT}/health', timeout=2)" 2>/dev/null; then
    echo "[Slurm] Retriever Server ready!"
    break
  fi
  sleep 1
done

export N_GPUS="${N_GPUS:-4}"
export RETRIEVER_URL="http://127.0.0.1:${RETRIEVER_PORT}/retrieve"

bash "${TARGET_SCRIPT}"
