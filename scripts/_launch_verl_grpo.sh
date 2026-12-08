#!/usr/bin/env bash
# Shared veRL >= 0.5 + Search-R1 multi-turn GRPO launcher for Qwen3-4B.
# Invoked by:
#   - scripts/train_grpo_baseline_em.sh     (Exp 1: w. info_loss_mask + binary EM)
#   - scripts/train_grpo_ablation_nomask.sh (Exp 2: w.o. info_loss_mask + binary EM)
#   - scripts/train_grpo_ours_shaped.sh     (Exp 3: w. info_loss_mask + composite shaped reward)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
# Note: Do NOT set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True here, as vLLM V1 CuMemAllocator
# sleep-mode memory pool explicitly asserts `"expandable_segments:True" not in PYTORCH_CUDA_ALLOC_CONF`.
unset PYTORCH_CUDA_ALLOC_CONF || true

MODEL_PATH="${MODEL_PATH:-/root/autodl-tmp/models/Qwen3-4B}"
if [[ ! -d "${MODEL_PATH}" ]]; then
  MODEL_PATH="Qwen/Qwen3-4B"
fi

N_GPUS="${N_GPUS:-2}"
TRAIN_FILES="${TRAIN_FILES:-${REPO_ROOT}/data/processed/train.parquet}"
VAL_FILES="${VAL_FILES:-${REPO_ROOT}/data/processed/val.parquet}"
RETRIEVER_URL="${RETRIEVER_URL:-http://127.0.0.1:8000/retrieve}"

TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-64}"
PPO_MINI_BATCH="${PPO_MINI_BATCH:-32}"
if [[ "${N_GPUS}" -ge 4 ]]; then
  MICRO_BATCH_PER_GPU="${MICRO_BATCH_PER_GPU:-8}"
  LOGPROB_MICRO_BATCH_PER_GPU="${LOGPROB_MICRO_BATCH_PER_GPU:-16}"
  REF_PARAM_OFFLOAD="${REF_PARAM_OFFLOAD:-False}"
else
  MICRO_BATCH_PER_GPU="${MICRO_BATCH_PER_GPU:-4}"
  LOGPROB_MICRO_BATCH_PER_GPU="${LOGPROB_MICRO_BATCH_PER_GPU:-8}"
  REF_PARAM_OFFLOAD="${REF_PARAM_OFFLOAD:-True}"
fi
ROLLOUT_N="${ROLLOUT_N:-5}"
MAX_TURNS="${MAX_TURNS:-4}"
TOPK="${TOPK:-3}"
MAX_PROMPT_LEN="${MAX_PROMPT_LEN:-320}"
MAX_RESP_LEN="${MAX_RESP_LEN:-1536}"
MAX_TURN_TOKENS="${MAX_TURN_TOKENS:-512}"
MAX_OBS_LEN="${MAX_OBS_LEN:-448}"
LR="${LR:-1e-6}"
KL_COEF="${KL_COEF:-0.001}"
TOTAL_STEPS="${TOTAL_STEPS:-120}"
SAVE_FREQ="${SAVE_FREQ:-30}"
TEST_FREQ="${TEST_FREQ:-30}"
LOGGER_LIST="${LOGGER_LIST:-['console']}"
CKPT_DIR="${CKPT_DIR:-/root/autodl-tmp/checkpoints/${EXP_NAME}}"

EXP_NAME="${EXP_NAME:?EXP_NAME must be set by caller script}"
STATE_MASKING="${STATE_MASKING:?STATE_MASKING (True/False) must be set by caller script}"
REWARD_FN_NAME="${REWARD_FN_NAME:?REWARD_FN_NAME must be set by caller script}"

REWARD_FILE="${REPO_ROOT}/src/verl_integration/reward_fn.py"
ENTRYPOINT_MODULE="${VERL_ENTRYPOINT:-src.verl_integration.main_search_ppo}"

if [[ "${N_GPUS}" -eq 1 ]]; then
  VLLM_MEM_UTIL="${VLLM_MEM_UTIL:-0.35}"
else
  VLLM_MEM_UTIL="${VLLM_MEM_UTIL:-0.45}"
fi
USE_REMOVE_PADDING="${USE_REMOVE_PADDING:-False}"
ATTN_IMPL_ARG=("+actor_rollout_ref.model.override_config.attn_implementation=sdpa")
if python3 -c "import flash_attn; assert not getattr(flash_attn, '__version__', '').endswith('shim')" >/dev/null 2>&1; then
  USE_REMOVE_PADDING="True"
  ATTN_IMPL_ARG=()
fi

CMD=(
  python3 -m "${ENTRYPOINT_MODULE}"
  algorithm.adv_estimator=grpo
  algorithm.use_kl_in_reward=False
  data.train_files="${TRAIN_FILES}"
  data.val_files="${VAL_FILES}"
  data.train_batch_size="${TRAIN_BATCH_SIZE}"
  data.val_batch_size=128
  data.max_prompt_length="${MAX_PROMPT_LEN}"
  data.max_response_length="${MAX_RESP_LEN}"
  data.filter_overlong_prompts=True
  data.truncation=error
  actor_rollout_ref.model.path="${MODEL_PATH}"
  actor_rollout_ref.model.enable_gradient_checkpointing=True
  actor_rollout_ref.model.use_remove_padding="${USE_REMOVE_PADDING}"
  "${ATTN_IMPL_ARG[@]}"
  actor_rollout_ref.actor.optim.lr="${LR}"
  actor_rollout_ref.actor.ppo_mini_batch_size="${PPO_MINI_BATCH}"
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="${MICRO_BATCH_PER_GPU}"
  actor_rollout_ref.actor.use_kl_loss=True
  actor_rollout_ref.actor.kl_loss_coef="${KL_COEF}"
  actor_rollout_ref.actor.kl_loss_type=low_var_kl
  actor_rollout_ref.actor.entropy_coeff=0.0
  "actor_rollout_ref.actor.checkpoint.save_contents=['hf_model']"
  actor_rollout_ref.rollout.name=vllm
  actor_rollout_ref.rollout.n="${ROLLOUT_N}"
  actor_rollout_ref.rollout.temperature=1.0
  actor_rollout_ref.rollout.gpu_memory_utilization="${VLLM_MEM_UTIL}"
  actor_rollout_ref.rollout.tensor_model_parallel_size=1
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu="${LOGPROB_MICRO_BATCH_PER_GPU}"
  +actor_rollout_ref.rollout.detokenize=True
  "+actor_rollout_ref.rollout.stop=['</search>','</answer>']"
  +actor_rollout_ref.rollout.include_stop_str_in_output=True
  +actor_rollout_ref.rollout.max_tokens="${MAX_TURN_TOKENS}"
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu="${LOGPROB_MICRO_BATCH_PER_GPU}"
  actor_rollout_ref.ref.fsdp_config.param_offload="${REF_PARAM_OFFLOAD}"
  custom_reward_function.path="${REWARD_FILE}"
  custom_reward_function.name="${REWARD_FN_NAME}"
  +search_r1.retriever_url="${RETRIEVER_URL}"
  +search_r1.topk="${TOPK}"
  +search_r1.max_turns="${MAX_TURNS}"
  +search_r1.max_obs_length="${MAX_OBS_LEN}"
  +search_r1.state_masking="${STATE_MASKING}"
  trainer.critic_warmup=0
  "trainer.logger=${LOGGER_LIST}"
  trainer.project_name="Agentic-Search-R1"
  trainer.experiment_name="${EXP_NAME}"
  trainer.default_local_dir="${CKPT_DIR}"
  trainer.max_actor_ckpt_to_keep=1
  trainer.n_gpus_per_node="${N_GPUS}"
  trainer.nnodes=1
  trainer.save_freq="${SAVE_FREQ}"
  trainer.test_freq="${TEST_FREQ}"
  trainer.val_before_train=False
  trainer.total_training_steps="${TOTAL_STEPS}"
)

echo "=================================================================="
echo "[Agentic-Search-R1] Experiment : ${EXP_NAME}"
echo "  Base Model     : ${MODEL_PATH}"
echo "  GPUs           : ${N_GPUS}"
echo "  State Masking  : ${STATE_MASKING} (Retrieved Token Loss Masking)"
echo "  Reward Fn      : ${REWARD_FN_NAME}"
echo "  Steps / GroupG : ${TOTAL_STEPS} steps, G=${ROLLOUT_N}, max_turns=${MAX_TURNS}"
echo "  Ckpt Dir       : ${CKPT_DIR} (max_actor_ckpt_to_keep=1)"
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
