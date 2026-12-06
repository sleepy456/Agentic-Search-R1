"""veRL custom reward entrypoint bridge (`custom_reward_function.path`).

In `veRL` (Volcano Engine RL for LLMs), passing:
    custom_reward_function.path=src/verl_integration/reward_fn.py
    custom_reward_function.name=verl_compute_score_shaped   # or verl_compute_score_em
allows `RewardManager` to invoke our custom reward logic directly on every rollout trajectory
without patching `veRL`'s internal core package.
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Dict, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.rewards.qa_rewards import compute_score_detailed, compute_score_em


def verl_compute_score_em(
    data_source: str,
    solution_str: str,
    ground_truth: Any,
    extra_info: Optional[Dict[str, Any]] = None,
) -> float:
    """Baseline Search-R1 binary Exact Match reward (`1.0` or `0.0`)."""
    return float(compute_score_em(data_source, solution_str, ground_truth, extra_info))


def verl_compute_score_shaped(
    data_source: str,
    solution_str: str,
    ground_truth: Any,
    extra_info: Optional[Dict[str, Any]] = None,
) -> float:
    """Ours: Three-component efficiency-shaped reward (`0.7*EM + 0.3*F1` + format gate + dup/step penalty).

    Returns a scalar `float` for compatibility across both older and newer `veRL` NaiveRewardManager
    versions (which expect either `float` or `dict['score']`).
    """
    del data_source, extra_info
    metrics = compute_score_detailed(solution_str, ground_truth)
    return float(metrics["score"])
