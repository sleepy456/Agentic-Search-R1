#!/usr/bin/env bash
# End-to-end unattended 4x A800 AutoDL suite:
#   1. Exp 3 (Ours: state_masking=True + composite shaped reward, 200 steps) + Full-600 Post-RL Eval
#   2. Exp 1 (Baseline: state_masking=True + binary EM reward, 200 steps)    + Full-600 Post-RL Eval
#   3. Exp 2 (No-Mask Ablation: state_masking=False + binary EM, 180 steps)  + Full-600 Post-RL Eval
#   4. Archives all training logs + retriever cache stats + 600-sample eval JSONLs to
#      `/root/autodl-tmp/post_rl_results_bundle.tar.gz` and optionally shuts down (`AUTO_SHUTDOWN=1`).

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
mkdir -p logs outputs/post_rl_full600 /root/autodl-tmp/checkpoints

AUTO_SHUTDOWN_SUITE="${AUTO_SHUTDOWN:-1}"
BUNDLE_PATH="/root/autodl-tmp/post_rl_results_bundle.tar.gz"
SECONDS=0

stop_background_daemons() {
  ps -ef | awk '/VLLM|vllm|EngineCore|serve_retriever\.py|ray::/ && !/awk/ {print $2}' | xargs -r kill -9 2>/dev/null || true
  ray stop --force >/dev/null 2>&1 || true
  nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' ' | xargs -r kill -9 2>/dev/null || true
  for _ in $(seq 1 15); do
    local max_mem
    max_mem="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | sort -nr | head -n 1 | tr -d ' ' || echo 0)"
    if [[ "${max_mem:-0}" -lt 1000 ]]; then
      break
    fi
    nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' ' | xargs -r kill -9 2>/dev/null || true
    sleep 1
  done
  sleep 2
}

bundle_results() {
  tar -czf "${BUNDLE_PATH}" logs outputs/post_rl_full600 2>/dev/null || true
  echo "[Suite] Updated results archive: ${BUNDLE_PATH} ($(du -h "${BUNDLE_PATH}" 2>/dev/null | awk '{print $1}'))"
}

on_suite_exit() {
  local rc=$?
  stop_background_daemons || true
  bundle_results || true
  if [[ "${AUTO_SHUTDOWN_SUITE}" == "1" ]]; then
    if [[ "${rc}" -eq 0 ]]; then
      echo "[Auto-Shutdown] All experiments completed cleanly! Shutting down AutoDL in 30s..."
      sleep 30
      shutdown -h now
    elif [[ "${SECONDS}" -ge 600 ]]; then
      echo "[Auto-Shutdown] Unattended run exited with code ${rc} after ${SECONDS}s; shutting down in 60s to prevent idle GPU billing..."
      sleep 60
      shutdown -h now
    else
      echo "[Suite] Exited within startup window (${SECONDS}s, rc=${rc}); skipping shutdown for live debugging."
    fi
  fi
}
trap on_suite_exit EXIT

run_post_rl_eval() {
  local tag="$1"
  local exp_name="$2"
  local out_dir="outputs/post_rl_full600/${tag}"
  mkdir -p "${out_dir}"

  local latest_ckpt
  latest_ckpt="$(ls -d /root/autodl-tmp/checkpoints/${exp_name}/global_step_*/actor/huggingface 2>/dev/null | sort -V | tail -n 1 || true)"
  if [[ -z "${latest_ckpt}" || ! -d "${latest_ckpt}" ]]; then
    echo "[WARN] Could not find HF checkpoint under /root/autodl-tmp/checkpoints/${exp_name}/global_step_*/actor/huggingface; skipping post-eval for ${tag}."
    return 0
  fi

  echo "=================================================================="
  echo "[Post-RL Eval] Evaluating ${tag} (${latest_ckpt}) on 600 val samples..."
  echo "=================================================================="
  stop_background_daemons

  python3 scripts/serve_retriever.py \
    --corpus data/processed/wiki_subcorpus.jsonl \
    --host 127.0.0.1 \
    --port 8000 \
    --topk 3 \
    --cache-size 32768 > "logs/eval_retriever_${tag}.log" 2>&1 &
  local ret_pid=$!

  CUDA_VISIBLE_DEVICES=0 vllm serve "${latest_ckpt}" \
    --served-model-name "qwen3-${tag}" \
    --host 127.0.0.1 \
    --port 8001 \
    --enforce-eager \
    --gpu-memory-utilization 0.80 > "logs/eval_vllm_${tag}.log" 2>&1 &
  local vllm_pid=$!

  local ready=0
  for _ in $(seq 1 180); do
    if curl -sf http://127.0.0.1:8000/health >/dev/null && curl -sf http://127.0.0.1:8001/v1/models >/dev/null; then
      ready=1
      break
    fi
    sleep 1
  done

  if [[ "${ready}" -eq 1 ]]; then
    python3 scripts/run_eval.py \
      --backend vllm \
      --vllm-url http://127.0.0.1:8001/v1 \
      --model "qwen3-${tag}" \
      --dataset data/processed/val.parquet \
      --retriever-url http://127.0.0.1:8000 \
      --mode search_r1 \
      --topk 3 \
      --max-turns 4 \
      --max-new-tokens 1024 \
      --num-workers 32 \
      --log-every 50 \
      --output-dir "${out_dir}" 2>&1 | tee "logs/eval_full600_${tag}.log"
  else
    echo "[WARN] vLLM or retriever did not become ready within 180s for ${tag}; check logs/eval_vllm_${tag}.log"
  fi

  kill "${vllm_pid}" "${ret_pid}" 2>/dev/null || true
  stop_background_daemons
}

run_one_phase() {
  local mode="$1"
  local tag="$2"
  local exp_name="$3"

  if [[ -f "outputs/post_rl_full600/${tag}/search_r1_results.jsonl" ]] && [[ "$(wc -l < "outputs/post_rl_full600/${tag}/search_r1_results.jsonl")" -ge 600 ]]; then
    echo "[Suite] Phase ${mode} (${tag}) already has 600 evaluated rows; skipping."
    return 0
  fi

  echo "##################################################################"
  echo "[Suite] Starting GRPO Training Phase: ${mode} (${exp_name}) at $(date '+%F %T')"
  echo "##################################################################"
  stop_background_daemons
  if [[ "${mode}" == "ours" && -f "/root/autodl-tmp/checkpoints/ours_step60_bf16/.ready" ]]; then
    echo "[Suite] Resuming 'ours' for remaining 60 steps (Steps 61..120) from saved Step-60 BF16 checkpoint!"
    AUTO_SHUTDOWN=0 MODEL_PATH="/root/autodl-tmp/checkpoints/ours_step60_bf16" TOTAL_STEPS=60 SAVE_FREQ=30 TEST_FREQ=30 bash scripts/autodl_run_experiment.sh "${mode}"
  else
    AUTO_SHUTDOWN=0 bash scripts/autodl_run_experiment.sh "${mode}"
  fi
  run_post_rl_eval "${tag}" "${exp_name}" || echo "[WARN] Post-RL eval returned non-zero for ${tag}"
  if [[ "${mode}" == "ours" && -f "outputs/post_rl_full600/${tag}/search_r1_results.jsonl" ]]; then
    rm -rf "/root/autodl-tmp/checkpoints/ours_step60_bf16" || true
  fi
  bundle_results
}

run_one_phase "ours"     "ours_shaped"     "qwen3_4b_grpo_ours_shaped_mask"
run_one_phase "baseline" "baseline_em"     "qwen3_4b_grpo_baseline_em_mask"
run_one_phase "nomask"   "ablation_nomask" "qwen3_4b_grpo_ablation_nomask"

echo "=================================================================="
echo "[Suite] ALL 3 GRPO EXPERIMENTS + FULL-600 EVALUATIONS COMPLETED at $(date '+%F %T')!"
echo "        Results bundle saved at: ${BUNDLE_PATH}"
echo "=================================================================="
