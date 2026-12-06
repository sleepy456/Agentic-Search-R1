#!/usr/bin/env bash
# Exp 1 (Search-R1 Reproduction Baseline):
#   - Retrieved Token Loss Masking (`state_masking`) = True
#   - Outcome Reward = Binary Exact Match (`verl_compute_score_em`)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export EXP_NAME="${EXP_NAME:-qwen3_4b_grpo_baseline_em_mask}"
export STATE_MASKING="True"
export REWARD_FN_NAME="verl_compute_score_em"

exec bash "${SCRIPT_DIR}/_launch_verl_grpo.sh" "$@"
