"""Multi-turn Search-R1 interaction protocol and Retrieved Token Masking builder.

Covers three critical components shared between local debugging and veRL GRPO rollouts:
1. Prompt construction for Qwen3-4B (instruct & base modes) with explicit `<think>`,
   `<search>`, `<information>`, and `<answer>` tag contracts.
2. Step-level action parsing & stop-sequence truncation (`postprocess_prediction` +
   `parse_llm_action`), preventing runaway generation past `</search>` or `</answer>`.
3. Retrieved Token Masking (`info_loss_mask` / `state_masking`): packs variable-turn
   interleaved `[model_chunk, env_obs_chunk, ...]` token sequences into `[B, L_resp]`
   tensors where externally injected `<information>...</information>` tokens receive
   mask `0` (excluded from policy gradient & KL divergence losses) while model-generated
   tokens receive mask `1`.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np

from .bm25_engine import _split_search_r1_contents

ActionType = Literal["search", "answer", "invalid"]

SEARCH_R1_SYSTEM_PROMPT = (
    "You are a helpful reasoning assistant equipped with a search engine. "
    "Answer the user's question accurately.\n"
    "At each step, first reason inside <think> and </think>.\n"
    "If you lack factual knowledge or need to verify an entity, issue a concise search query "
    "inside <search> and </search>. The environment will return retrieved passages inside "
    "<information> and </information>.\n"
    "You may search multiple times if needed. Once you have sufficient evidence, provide "
    "only the final concise answer inside <answer> and </answer>."
)

_SEARCH_TAG_RE = re.compile(r"<search>(.*?)</search>", re.DOTALL)
_ANSWER_TAG_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
_THINK_TAG_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)


@dataclass(frozen=True)
class ParsedAction:
    """Structured result of parsing one single-turn LLM generation chunk."""

    action_type: ActionType
    content: str
    truncated_response: str
    think_content: Optional[str]
    has_strict_format: bool


def build_search_r1_prompt(question: str, mode: Literal["instruct", "base"] = "instruct") -> str:
    """Format an initial user question following the Search-R1 tag protocol."""
    clean_q = question.strip()
    if mode == "base":
        return (
            f"{SEARCH_R1_SYSTEM_PROMPT}\n\n"
            f"Question: {clean_q}\n"
            f"Assistant: <think>"
        )
    return f"{SEARCH_R1_SYSTEM_PROMPT}\n\nQuestion: {clean_q}\n"


def postprocess_prediction(raw_prediction: str) -> str:
    """Truncate LLM output right after the first closing `</search>` or `</answer>` tag.

    Mirrors `LLMGenerationManager._postprocess_responses` in Search-R1: if the rollout
    engine does not halt immediately on multi-token XML closing tags, any hallucinated
    `<information>` text after `</search>` is stripped before environment execution.
    """
    search_end = raw_prediction.find("</search>")
    answer_end = raw_prediction.find("</answer>")

    candidates = []
    if search_end != -1:
        candidates.append(search_end + len("</search>"))
    if answer_end != -1:
        candidates.append(answer_end + len("</answer>"))

    if not candidates:
        return raw_prediction
    cutoff = min(candidates)
    return raw_prediction[:cutoff]


def parse_llm_action(raw_prediction: str) -> ParsedAction:
    """Extract the first executable `<search>` or `<answer>` action from an LLM turn."""
    truncated = postprocess_prediction(raw_prediction)

    think_matches = _THINK_TAG_RE.findall(truncated)
    think_text = think_matches[-1].strip() if think_matches else None

    # Enforce forbidden tag check: model must NEVER fabricate `<information>` blocks itself
    fabricated_info = "<information>" in truncated or "</information>" in truncated

    search_matches = list(_SEARCH_TAG_RE.finditer(truncated))
    answer_matches = list(_ANSWER_TAG_RE.finditer(truncated))

    # Determine whichever valid closing tag came first after truncation
    if search_matches and (not answer_matches or search_matches[0].start() < answer_matches[0].start()):
        query = search_matches[0].group(1).strip()
        # Strict format requires: non-empty query, preceded by closed <think>...</think>, no fabricated <information>
        strict_ok = (
            bool(query)
            and not fabricated_info
            and think_text is not None
            and truncated.strip().endswith("</search>")
            and len(search_matches) == 1
        )
        if query:
            return ParsedAction(
                action_type="search",
                content=query,
                truncated_response=truncated,
                think_content=think_text,
                has_strict_format=strict_ok,
            )

    if answer_matches:
        ans = answer_matches[0].group(1).strip()
        strict_ok = (
            bool(ans)
            and not fabricated_info
            and think_text is not None
            and truncated.strip().endswith("</answer>")
            and len(answer_matches) == 1
        )
        if ans:
            return ParsedAction(
                action_type="answer",
                content=ans,
                truncated_response=truncated,
                think_content=think_text,
                has_strict_format=strict_ok,
            )

    return ParsedAction(
        action_type="invalid",
        content="",
        truncated_response=truncated,
        think_content=think_text,
        has_strict_format=False,
    )


def passages_to_string(retrieval_items: Sequence[Dict[str, Any]]) -> str:
    """Format `/retrieve` items into Search-R1's `Doc i(Title: ...) ...` layout.

    Accepts both scored items `{"document": {"contents": ...}, "score": ...}`
    and unscored items `{"contents": ...}`.
    """
    lines: List[str] = []
    for idx, item in enumerate(retrieval_items, start=1):
        doc_obj = item.get("document", item) if isinstance(item, dict) else {}
        if "title" in doc_obj and "text" in doc_obj and doc_obj["title"]:
            title = str(doc_obj["title"]).strip()
            body = str(doc_obj["text"]).strip()
        else:
            contents = str(doc_obj.get("contents", "")).strip()
            title, body = _split_search_r1_contents(contents)
        title_display = title if title else "Untitled"
        lines.append(f"Doc {idx}(Title: {title_display}) {body}")
    return "\n".join(lines)


def format_information_block(retrieval_items: Sequence[Dict[str, Any]]) -> str:
    """Wrap formatted passages in Search-R1's `\n\n<information>...</information>\n\n` block."""
    if not retrieval_items:
        return "\n\n<information>No relevant documents found.</information>\n\n"
    formatted = passages_to_string(retrieval_items)
    return f"\n\n<information>{formatted}</information>\n\n"


@dataclass(frozen=True)
class TrajectorySegment:
    """Tokenized segment in an interleaved multi-turn rollout trajectory.

    Attributes:
        token_ids: Token IDs of this segment (1D sequence).
        is_model_generated: True for LLM policy outputs (`<think>`, `<search>`, `<answer>`);
            False for environment-injected `<information>...</information>` observations.
    """

    token_ids: Sequence[int]
    is_model_generated: bool


@dataclass
class PackedRolloutBatch:
    """Padded batch tensors ready for GRPO policy gradient & KL loss computation.

    Shapes (with batch size B, padded prompt length P, padded response length R):
        input_ids:       int64[B, P + R]   (left-padded prompts + right-padded responses)
        attention_mask:  int64[B, P + R]   (1 on real tokens, 0 on pad tokens)
        response_ids:    int64[B, R]       (right-padded interleaved response + info tokens)
        response_mask:   int64[B, R]       (1 on ALL non-pad response+info tokens, 0 on pad)
        info_loss_mask:  int64[B, R]       (1 ONLY on LLM-generated tokens; 0 on `<information>` & pad)
    """

    input_ids: np.ndarray
    attention_mask: np.ndarray
    response_ids: np.ndarray
    response_mask: np.ndarray
    info_loss_mask: np.ndarray


def pack_interleaved_rollouts(
    prompt_token_ids: Sequence[Sequence[int]],
    trajectory_segments: Sequence[Sequence[TrajectorySegment]],
    pad_token_id: int = 0,
    max_response_length: Optional[int] = None,
) -> PackedRolloutBatch:
    """Pack multi-turn interleaved rollouts and construct Retrieved Token Masking tensors.

    Follows veRL / Search-R1 padding & masking conventions:
    - Prompts are **left-padded** to `P = max_i len(prompt_i)` so the boundary between
      prompt and response aligns across all `B` trajectories at column `P`.
    - Responses (interleaved model outputs + `<information>` observations) are
      **right-padded** to `R = min(max_response_length, max_i len(resp_i))`.
    - `response_mask[b, t] = 1` for every valid token in the response region (used when
      Retrieved Token Masking is disabled in ablations).
    - `info_loss_mask[b, t] = 1` **strictly** for policy-generated tokens, and `0` for
      environment `<information>` tokens and padding tokens (used in Search-R1 GRPO).
    """
    if len(prompt_token_ids) != len(trajectory_segments):
        raise ValueError(
            f"Batch size mismatch: {len(prompt_token_ids)} prompts vs "
            f"{len(trajectory_segments)} trajectories."
        )
    batch_size = len(prompt_token_ids)
    if batch_size == 0:
        raise ValueError("Cannot pack an empty rollout batch.")

    max_prompt_len = max((len(p) for p in prompt_token_ids), default=0)
    if max_prompt_len == 0:
        raise ValueError("Prompts must contain at least one token.")

    flat_resp_ids: List[List[int]] = []
    flat_info_masks: List[List[int]] = []

    for seg_list in trajectory_segments:
        r_ids: List[int] = []
        l_mask: List[int] = []
        for seg in seg_list:
            seg_ids = [int(t) for t in seg.token_ids]
            r_ids.extend(seg_ids)
            mask_val = 1 if seg.is_model_generated else 0
            l_mask.extend([mask_val] * len(seg_ids))
        if max_response_length is not None and len(r_ids) > max_response_length:
            r_ids = r_ids[:max_response_length]
            l_mask = l_mask[:max_response_length]
        flat_resp_ids.append(r_ids)
        flat_info_masks.append(l_mask)

    max_resp_len = max((len(r) for r in flat_resp_ids), default=1)
    max_resp_len = max(1, max_resp_len)

    prompt_arr = np.full((batch_size, max_prompt_len), pad_token_id, dtype=np.int64)
    prompt_attn = np.zeros((batch_size, max_prompt_len), dtype=np.int64)

    response_ids = np.full((batch_size, max_resp_len), pad_token_id, dtype=np.int64)
    response_mask = np.zeros((batch_size, max_resp_len), dtype=np.int64)
    info_loss_mask = np.zeros((batch_size, max_resp_len), dtype=np.int64)

    for b in range(batch_size):
        p_tokens = prompt_token_ids[b]
        p_len = len(p_tokens)
        # Left-pad prompt
        prompt_arr[b, max_prompt_len - p_len :] = np.asarray(p_tokens, dtype=np.int64)
        prompt_attn[b, max_prompt_len - p_len :] = 1

        # Right-pad response & masks
        r_tokens = flat_resp_ids[b]
        r_len = len(r_tokens)
        if r_len > 0:
            response_ids[b, :r_len] = np.asarray(r_tokens, dtype=np.int64)
            response_mask[b, :r_len] = 1
            info_loss_mask[b, :r_len] = np.asarray(flat_info_masks[b], dtype=np.int64)

    input_ids = np.concatenate([prompt_arr, response_ids], axis=1)
    attention_mask = np.concatenate([prompt_attn, response_mask], axis=1)

    return PackedRolloutBatch(
        input_ids=input_ids,
        attention_mask=attention_mask,
        response_ids=response_ids,
        response_mask=response_mask,
        info_loss_mask=info_loss_mask,
    )
