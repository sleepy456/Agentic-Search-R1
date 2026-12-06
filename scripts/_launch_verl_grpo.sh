#!/usr/bin/env bash
# Shared veRL + Search-R1 multi-turn GRPO launcher for Qwen3-4B.
# Invoked by:
#   - scripts/train_grpo_baseline_em.sh     (Exp 1: w. info_loss_mask + binary EM)
#   - scripts/train_grpo_ablation_nomask.sh (Exp 2: w.o. info_loss_mask + binary EM)
#   - scripts/train_grpo_ours_shaped.sh     (Exp 3: w. info_loss_mask + composite shaped reward)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3-4B}"
N_GPUS="${N_GPUS:-4}"
TRAIN_FILES="${TRAIN_FILES:-${REPO_ROOT}/data/processed/train.parquet}"
VAL_FILES="${VAL_FILES:-${REPO_ROOT}/data/processed/val.parquet}"
RETRIEVER_URL="${RETRIEVER_URL:-http://127.0.0.1:8000/retrieve}"

TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-128}"
PPO_MINI_BATCH="${PPO_MINI_BATCH:-64}"
MICRO_BATCH_PER_GPU="${MICRO_BATCH_PER_GPU:-8}"
ROLLOUT_N="${ROLLOUT_N:-5}"
MAX_TURNS="${MAX_TURNS:-4}"
TOPK="${TOPK:-3}"
LR="${LR:-1e-6}"
KL_COEF="${KL_COEF:-0.001}"
TOTAL_STEPS="${TOTAL_STEPS:-220}"

EXP_NAME="${EXP_NAME:?EXP_NAME must be set by caller script}"
STATE_MASKING="${STATE_MASKING:?STATE_MASKING (true/false) must be set by caller script}"
REWARD_FN_NAME="${REWARD_FN_NAME:?REWARD_FN_NAME must be set by caller script}"

REWARD_FILE="${REPO_ROOT}/src/verl_integration/reward_fn.py"
ENTRYPOINT_MODULE="${VERL_ENTRYPOINT:-verl.trainer.main_ppo}"

CMD=(
  python3 -m "${ENTRYPOINT_MODULE}"
  algorithm.adv_estimator=grpo
  data.train_files="${TRAIN_FILES}"
  data.val_files="${VAL_FILES}"
  data.train_batch_size="${TRAIN_BATCH_SIZE}"
  data.val_batch_size=256
  data.max_prompt_length=2048
  data.max_response_length=2048
  data.max_start_length=1024
  data.max_obs_length=512
  actor_rollout_ref.model.path="${MODEL_PATH}"
  actor_rollout_ref.model.enable_gradient_checkpointing=True
  actor_rollout_ref.model.use_remove_padding=True
  actor_rollout_ref.actor.optim.lr="${LR}"
  actor_rollout_ref.actor.ppo_mini_batch_size="${PPO_MINI_BATCH}"
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="${MICRO_BATCH_PER_GPU}"
  actor_rollout_ref.actor.use_kl_loss=True
  actor_rollout_ref.actor.kl_loss_coef="${KL_COEF}"
  actor_rollout_ref.actor.kl_loss_type=low_var_kl
  actor_rollout_ref.actor.state_masking="${STATE_MASKING}"
  actor_rollout_ref.rollout.name=vllm
  actor_rollout_ref.rollout.n="${ROLLOUT_N}"
  actor_rollout_ref.rollout.temperature=1.0
  actor_rollout_ref.rollout.gpu_memory_utilization=0.60
  actor_rollout_ref.rollout.tensor_model_parallel_size=1
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=16
  actor_rollout_ref.ref.fsdp_config.param_offload=True
  custom_reward_function.path="${REWARD_FILE}"
  custom_reward_function.name="${REWARD_FN_NAME}"
  +retriever.url="${RETRIEVER_URL}"
  +retriever.topk="${TOPK}"
  +max_turns="${MAX_TURNS}"
  trainer.n_gpus_per_node="${N_GPUS}"
  trainer.nnodes=1
  trainer.save_freq=50
  trainer.test_freq=25
  trainer.project_name="Agentic-Search-R1"
  trainer.experiment_name="${EXP_NAME}"
  trainer.total_training_steps="${TOTAL_STEPS}"
)

echo "=================================================================="
echo "[Agentic-Search-R1] Experiment : ${EXP_NAME}"
echo "  Base Model     : ${MODEL_PATH}"
echo "  GPUs           : ${N_GPUS}"
echo "  State Masking  : ${STATE_MASKING} (Retrieved Token Loss Masking)"
echo "  Reward Fn      : ${REWARD_FN_NAME}"
echo "  Steps / GroupG : ${TOTAL_STEPS} steps, G=${ROLLOUT_N}, max_turns=${MAX_TURNS}"
echo "=================================================================="

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  printf '%q ' "${CMD[@]}"
  echo
  exit 0
fi

"${CMD[@]}"

# Optional unattended cloud auto-shutdown (e.g., AutoDL: `AUTO_SHUTDOWN=1 bash scripts/...`)
if [[ "${AUTO_SHUTDOWN:-0}" == "1" ]]; then
  echo "[Auto-Shutdown] Training finished cleanly; shutting down instance in 30s..."
  sleep 30
  shutdown -h now
fi
