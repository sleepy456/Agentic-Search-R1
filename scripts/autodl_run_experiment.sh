#!/usr/bin/env bash
# One-click unattended AutoDL launcher (starts retriever server, runs full GRPO training,
# logs all metrics to `logs/<exp>.log`, and optionally shuts down the AutoDL instance when done).
#
# Usage (inside AutoDL terminal or tmux):
#   AUTO_SHUTDOWN=1 N_GPUS=2 bash scripts/autodl_run_experiment.sh ours
#   AUTO_SHUTDOWN=1 N_GPUS=2 bash scripts/autodl_run_experiment.sh baseline
#   AUTO_SHUTDOWN=1 N_GPUS=2 bash scripts/autodl_run_experiment.sh nomask

set -euo pipefail

MODE="${1:-ours}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
mkdir -p logs /root/autodl-tmp/checkpoints

export OMP_NUM_THREADS=4
export RAY_DEDUP_LOGS=0

case "${MODE}" in
  ours)
    TARGET_SCRIPT="scripts/train_grpo_ours_shaped.sh"
    LOG_NAME="exp3_ours_shaped"
    ;;
  baseline)
    TARGET_SCRIPT="scripts/train_grpo_baseline_em.sh"
    LOG_NAME="exp1_baseline_em"
    ;;
  nomask)
    TARGET_SCRIPT="scripts/train_grpo_ablation_nomask.sh"
    LOG_NAME="exp2_ablation_nomask"
    ;;
  *)
    echo "Unknown mode: ${MODE} (choose: ours | baseline | nomask)"
    exit 1
    ;;
esac

# Auto-detect number of visible GPUs if N_GPUS was not explicitly specified
if [[ -z "${N_GPUS:-}" ]]; then
  N_GPUS="$(nvidia-smi -L | wc -l | tr -d ' ')"
fi
export N_GPUS

echo "[1/2] Starting local BM25 + LRU cache retriever on 127.0.0.1:8000 ..."
ps -ef | awk '/serve_retriever\.py/ && !/awk/ {print $2}' | xargs -r kill -9 || true
python3 scripts/serve_retriever.py \
  --corpus data/processed/wiki_subcorpus.jsonl \
  --host 127.0.0.1 \
  --port 8000 \
  --topk 3 \
  --cache-size 32768 > "logs/retriever_${LOG_NAME}.log" 2>&1 &
RET_PID=$!

cleanup() {
  kill "${RET_PID}" 2>/dev/null || true
  ray stop --force >/dev/null 2>&1 || true
}
trap cleanup EXIT

for _ in $(seq 1 30); do
  if curl -sf http://127.0.0.1:8000/health >/dev/null; then
    echo "      Retriever healthy!"
    break
  fi
  sleep 1
done

echo "[2/2] Launching ${MODE} on ${N_GPUS} GPU(s) -> logging to logs/${LOG_NAME}.log ..."
AUTO_SHUTDOWN_FLAG="${AUTO_SHUTDOWN:-0}"
AUTO_SHUTDOWN=0 bash "${TARGET_SCRIPT}" 2>&1 | tee "logs/${LOG_NAME}.log"

echo "[Done] Experiment ${LOG_NAME} completed! Retriever stats:"
curl -s http://127.0.0.1:8000/stats | tee "logs/retriever_stats_${LOG_NAME}.json"
echo ""

if [[ "${AUTO_SHUTDOWN_FLAG}" == "1" ]]; then
  echo "[Auto-Shutdown] Shutting down AutoDL instance in 30 seconds to stop billing..."
  sleep 30
  shutdown -h now
fi
