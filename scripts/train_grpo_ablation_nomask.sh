#!/usr/bin/env bash
# Exp 2 (Retrieved Token Loss Masking Ablation - reproduces Search-R1 Table 4/6 & Figure 3):
#   - Retrieved Token Loss Masking (`state_masking`) = False  <-- computes PG & KL loss on <information> tokens!
#   - Outcome Reward = Binary Exact Match (`verl_compute_score_em`)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export EXP_NAME="${EXP_NAME:-qwen3_4b_grpo_ablation_nomask}"
export STATE_MASKING="False"
export REWARD_FN_NAME="verl_compute_score_em"
export TOTAL_STEPS="${TOTAL_STEPS:-100}"
export SAVE_FREQ="${SAVE_FREQ:-25}"
export TEST_FREQ="${TEST_FREQ:-25}"

exec bash "${SCRIPT_DIR}/_launch_verl_grpo.sh" "$@"
