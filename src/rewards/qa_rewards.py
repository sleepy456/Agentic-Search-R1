"""Verifiable outcome and efficiency-shaped reward functions for Agentic-Search-R1.

Provides two `veRL`-compatible reward entrypoints (`compute_score_em` and `compute_score`):
1. `compute_score_em`: Faithful reproduction of Search-R1 Equation (4) binary Exact Match
   reward (`1.0` if normalized `<answer>` matches any gold alias, else `0.0`).
2. `compute_score` (`compute_score_shaped`): Three-component composite reward designed for
   4B-scale multi-turn GRPO training, mitigating three failure modes observed in Search-R1
   (COLM 2025, Tables 11, 14, 16 & Figure 2a):
   - Dense cold-start bridge: `0.7 * EM + 0.3 * Token_F1` breaks all-zero GRPO groups
     (`std(r) == 0 -> A_hat == 0`) on multi-word entity answers without encouraging verbosity.
   - Strict protocol & anti-hacking gate: penalizes missing `<answer>` or model-fabricated
     `<information>` blocks (`-0.20`), while granting only a tiny `+0.05` structural bonus
     for valid `<think> -> (<search>) -> <answer>` adherence so the policy cannot "lazily farm"
     format rewards.
   - Duplicate & over-search penalty: leaves up to `free_search_budget = 2` unique searches
     completely unpenalized (preserving 1-hop and 2-hop reasoning), strongly penalizes
     near-duplicate queries (`Jaccard >= 0.80`, `-0.15` per repeat), and applies a mild
     conditional step cost beyond 2 unique searches to curb rollout stragglers.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import re
import string
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

# Match legitimate environment observation blocks immediately following a closing </search> tag.
_ENV_SEARCH_INFO_PAIR_RE = re.compile(
    r"(<search>.*?</search>)\s*(<information>.*?</information>)",
    re.DOTALL,
)
_SEARCH_RE = re.compile(r"<search>(.*?)</search>", re.DOTALL)
_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_ARTICLES_RE = re.compile(r"\b(a|an|the)\b", re.UNICODE)


def normalize_answer(text: str) -> str:
    """Standard SQuAD / NQ / HotpotQA answer normalization (lowercase, strip punct/articles)."""
    lowered = text.lower()
    no_punct = "".join(ch for ch in lowered if ch not in string.punctuation)
    no_articles = _ARTICLES_RE.sub(" ", no_punct)
    return " ".join(no_articles.split())


def extract_gold_targets(ground_truth: Any) -> List[str]:
    """Normalize `veRL` ground_truth field (`dict['target']`, `list[str]`, `np.ndarray`, or `str`)."""
    if isinstance(ground_truth, dict):
        raw = ground_truth.get("target", ground_truth.get("answers", ground_truth.get("answer", [])))
    else:
        raw = ground_truth

    if isinstance(raw, np.ndarray):
        raw = raw.tolist()

    if isinstance(raw, str):
        targets = [raw]
    elif isinstance(raw, Iterable):
        targets = [str(item) for item in raw if item is not None and str(item).strip()]
    else:
        targets = [str(raw)] if raw is not None else []

    return [t for t in targets if t.strip()]


def compute_exact_match(prediction: str, gold_targets: Sequence[str]) -> float:
    """Return `1.0` if normalized `prediction` equals any normalized target, else `0.0`."""
    if not prediction or not gold_targets:
        return 0.0
    norm_pred = normalize_answer(prediction)
    if not norm_pred:
        return 0.0
    for target in gold_targets:
        if norm_pred == normalize_answer(target):
            return 1.0
    return 0.0


def _single_pair_f1(pred_tokens: List[str], gold_tokens: List[str]) -> float:
    if not pred_tokens or not gold_targets_nonempty(gold_tokens):
        return 0.0
    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return 2.0 * precision * recall / (precision + recall)


def gold_targets_nonempty(tokens: Sequence[str]) -> bool:
    return len(tokens) > 0


def compute_token_f1(prediction: str, gold_targets: Sequence[str]) -> float:
    """Maximum normalized token-level F1 score across all acceptable gold aliases."""
    if not prediction or not gold_targets:
        return 0.0
    pred_tokens = normalize_answer(prediction).split()
    if not pred_tokens:
        return 0.0
    best_f1 = 0.0
    for target in gold_targets:
        gold_tokens = normalize_answer(target).split()
        if not gold_tokens:
            continue
        best_f1 = max(best_f1, _single_pair_f1(pred_tokens, gold_tokens))
    return best_f1


def isolate_assistant_response(solution_str: str) -> str:
    """Strip prompt prefix if `solution_str` contains full prompt + response text."""
    # Qwen2.5 / Qwen3 ChatML boundary
    chatml_marker = "<|im_start|>assistant"
    if chatml_marker in solution_str:
        _, after = solution_str.split(chatml_marker, 1)
        return after.lstrip("\r\n")

    # Search-R1 base prompt boundary
    base_marker = "Assistant:"
    if base_marker in solution_str:
        _, after = solution_str.split(base_marker, 1)
        return after.lstrip()

    return solution_str


def query_jaccard_similarity(q1: str, q2: str) -> float:
    """Token-set Jaccard similarity between two search queries."""
    s1 = set(normalize_answer(q1).split())
    s2 = set(normalize_answer(q2).split())
    if not s1 and not s2:
        return 1.0
    if not s1 or not s2:
        return 0.0
    return len(s1 & s2) / len(s1 | s2)


@dataclass(frozen=True)
class TrajectoryAnalysis:
    """Parsed diagnostics of a multi-turn Search-R1 trajectory."""

    extracted_answer: Optional[str]
    search_queries: List[str]
    num_searches: int
    unique_searches: int
    duplicate_searches: int
    fabricated_information: bool
    has_strict_format: bool


def analyze_trajectory(
    solution_str: str,
    dup_jaccard_threshold: float = 0.80,
) -> TrajectoryAnalysis:
    """Decompose a multi-turn trajectory into model turns vs environment `<information>` blocks.

    Crucially separates legitimate environment `<information>` blocks (injected right after
    `</search>`) from model-generated text BEFORE checking for fabricated `<information>` tags
    or extracting `<answer>`, preventing false positives or matching `<answer>` literals inside
    retrieved Wikipedia snippets.
    """
    resp = isolate_assistant_response(solution_str)

    # Strip legitimate `<information>...</information>` blocks that immediately follow `</search>`,
    # keeping the `<search>...</search>` turn itself in `model_only_text`.
    env_info_count = 0

    def _strip_env_info(match: re.Match[str]) -> str:
        nonlocal env_info_count
        env_info_count += 1
        return match.group(1) + "\n"

    model_only_text = _ENV_SEARCH_INFO_PAIR_RE.sub(_strip_env_info, resp)

    # Any `<information>` or `</information>` still left in `model_only_text` was fabricated by the LLM!
    fabricated_info = (
        "<information>" in model_only_text or "</information>" in model_only_text
    )

    raw_queries = [q.strip() for q in _SEARCH_RE.findall(model_only_text)]
    non_empty_queries = [q for q in raw_queries if q]
    has_empty_search = len(raw_queries) != len(non_empty_queries)

    # Count near-duplicate queries against all earlier queries in the same trajectory
    unique_queries: List[str] = []
    duplicate_count = 0
    for q in non_empty_queries:
        if any(query_jaccard_similarity(q, prev_q) >= dup_jaccard_threshold for prev_q in unique_queries):
            duplicate_count += 1
        else:
            unique_queries.append(q)

    # Extract final answer strictly from `model_only_text`
    answer_matches = [m.strip() for m in _ANSWER_RE.findall(model_only_text)]
    extracted_answer = answer_matches[-1] if answer_matches and answer_matches[-1] else None

    # Check strict `<think>` + tag hygiene across model turns:
    # Expected turn count = len(raw_queries) + (1 if answer_matches else 0)
    think_blocks = [t.strip() for t in _THINK_RE.findall(model_only_text) if t.strip()]
    expected_turns = len(raw_queries) + (1 if answer_matches else 0)

    # Balanced tag counts check
    tags_balanced = (
        model_only_text.count("<think>") == model_only_text.count("</think>")
        and model_only_text.count("<search>") == model_only_text.count("</search>")
        and model_only_text.count("<answer>") == model_only_text.count("</answer>")
    )

    strict_format = (
        extracted_answer is not None
        and len(answer_matches) == 1
        and not fabricated_info
        and not has_empty_search
        and tags_balanced
        and len(think_blocks) >= max(1, expected_turns)
        and model_only_text.rstrip().endswith("</answer>")
    )

    return TrajectoryAnalysis(
        extracted_answer=extracted_answer,
        search_queries=non_empty_queries,
        num_searches=len(non_empty_queries),
        unique_searches=len(unique_queries),
        duplicate_searches=duplicate_count,
        fabricated_information=fabricated_info,
        has_strict_format=strict_format,
    )


def compute_score_em(
    data_source: str,
    solution_str: str,
    ground_truth: Any,
    extra_info: Optional[Dict[str, Any]] = None,
) -> float:
    """Baseline Search-R1 outcome reward (Equation 4): pure binary Exact Match in {0.0, 1.0}."""
    del data_source, extra_info
    gold_targets = extract_gold_targets(ground_truth)
    analysis = analyze_trajectory(solution_str)
    if analysis.extracted_answer is None or analysis.fabricated_information:
        return 0.0
    return compute_exact_match(analysis.extracted_answer, gold_targets)


@dataclass(frozen=True)
class RewardConfig:
    """Hyperparameters for the three-component shaped efficiency reward."""

    em_weight: float = 0.70
    f1_weight: float = 0.30
    strict_format_bonus: float = 0.05
    invalid_format_penalty: float = -0.20
    duplicate_query_penalty: float = 0.15
    free_search_budget: int = 2
    excess_step_penalty_wrong: float = 0.05
    excess_step_penalty_correct: float = 0.02
    dup_jaccard_threshold: float = 0.80


def compute_score_detailed(
    solution_str: str,
    ground_truth: Any,
    config: RewardConfig = RewardConfig(),
) -> Dict[str, Union[float, int, bool]]:
    """Compute composite reward along with per-component diagnostic metrics for WandB/eval."""
    gold_targets = extract_gold_targets(ground_truth)
    analysis = analyze_trajectory(
        solution_str,
        dup_jaccard_threshold=config.dup_jaccard_threshold,
    )

    # Hard anti-hacking & missing-answer gate: never grant content score if model fabricated
    # `<information>` or failed to produce an `<answer>...</answer>` block.
    if analysis.fabricated_information or analysis.extracted_answer is None:
        return {
            "score": round(config.invalid_format_penalty, 6),
            "em": 0.0,
            "f1": 0.0,
            "answer_score": 0.0,
            "format_bonus": config.invalid_format_penalty,
            "dup_penalty": 0.0,
            "step_penalty": 0.0,
            "num_searches": analysis.num_searches,
            "duplicate_searches": analysis.duplicate_searches,
            "strict_format": False,
            "fabricated_info": analysis.fabricated_information,
        }

    em = compute_exact_match(analysis.extracted_answer, gold_targets)
    f1 = compute_token_f1(analysis.extracted_answer, gold_targets)
    answer_score = config.em_weight * em + config.f1_weight * f1

    format_bonus = config.strict_format_bonus if analysis.has_strict_format else 0.0
    dup_penalty = config.duplicate_query_penalty * float(analysis.duplicate_searches)

    excess_unique_steps = max(0, analysis.unique_searches - config.free_search_budget)
    step_rate = (
        config.excess_step_penalty_correct
        if em >= 1.0
        else config.excess_step_penalty_wrong
    )
    step_penalty = step_rate * float(excess_unique_steps)

    total_score = answer_score + format_bonus - dup_penalty - step_penalty
    # Floor at `invalid_format_penalty` so an extreme multi-duplicate trajectory doesn't blow up gradients
    total_score = max(config.invalid_format_penalty, total_score)

    return {
        "score": round(float(total_score), 6),
        "em": float(em),
        "f1": round(float(f1), 6),
        "answer_score": round(float(answer_score), 6),
        "format_bonus": round(float(format_bonus), 6),
        "dup_penalty": round(float(dup_penalty), 6),
        "step_penalty": round(float(step_penalty), 6),
        "num_searches": analysis.num_searches,
        "duplicate_searches": analysis.duplicate_searches,
        "strict_format": analysis.has_strict_format,
        "fabricated_info": False,
    }


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: Any,
    extra_info: Optional[Dict[str, Any]] = None,
) -> Dict[str, Union[float, int, bool]]:
    """Default `veRL` custom reward entrypoint returning `{'score': float, ...}`."""
    del data_source
    if isinstance(extra_info, dict) and extra_info.get("reward_mode") == "em_only":
        em_val = compute_score_em("", solution_str, ground_truth)
        return {"score": em_val, "em": em_val}
    return compute_score_detailed(solution_str, ground_truth)


def compute_grpo_group_advantages(
    group_scores: Sequence[float],
    eps: float = 1e-6,
) -> np.ndarray:
    """Compute standardized within-group GRPO advantages `A_hat_i = (r_i - mean) / (std + eps)`.

    Returns an all-zero vector if all trajectories in the group received identical rewards.
    """
    arr = np.asarray(group_scores, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("group_scores must be non-empty.")
    std = float(arr.std())
    if std < eps:
        return np.zeros_like(arr, dtype=np.float64)
    mean = float(arr.mean())
    return (arr - mean) / (std + eps)
