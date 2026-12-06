"""Public exports for `src.rewards`."""

from .qa_rewards import (
    RewardConfig,
    TrajectoryAnalysis,
    analyze_trajectory,
    compute_exact_match,
    compute_grpo_group_advantages,
    compute_score,
    compute_score_detailed,
    compute_score_em,
    compute_token_f1,
    extract_gold_targets,
    isolate_assistant_response,
    normalize_answer,
    query_jaccard_similarity,
)

__all__ = [
    "RewardConfig",
    "TrajectoryAnalysis",
    "normalize_answer",
    "extract_gold_targets",
    "compute_exact_match",
    "compute_token_f1",
    "isolate_assistant_response",
    "query_jaccard_similarity",
    "analyze_trajectory",
    "compute_score_em",
    "compute_score_detailed",
    "compute_score",
    "compute_grpo_group_advantages",
]
