#!/usr/bin/env bash
# Exp 3 (Ours - Efficiency-Shaped Composite Reward + Anti-Reward-Hacking Gate):
#   - Retrieved Token Loss Masking (`state_masking`) = True
#   - Reward = `verl_compute_score_shaped` (`0.7*EM + 0.3*F1`, `-0.20` anti-fabrication gate,
#              `+0.05` strict format bonus, `-0.15` Jaccard>=0.80 duplicate query penalty, free 2-search budget)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export EXP_NAME="${EXP_NAME:-qwen3_4b_grpo_ours_shaped_mask}"
export STATE_MASKING="True"
export REWARD_FN_NAME="verl_compute_score_shaped"

exec bash "${SCRIPT_DIR}/_launch_verl_grpo.sh" "$@"
