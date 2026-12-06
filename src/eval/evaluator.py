"""Multi-mode baseline evaluator (`direct`, `rag_single`, `search_r1`) for Qwen3-4B.

Designed to run zero-cost Stage 2 baselines and post-RL checkpoint evaluations on a single
24GB GPU (e.g., `1 x RTX 3090`) via either a local `vLLM` OpenAI-compatible server or
`transformers`, as well as deterministic `CallableBackend` mocks for fast unit testing.

Supported evaluation modes:
1. `direct`     : Closed-book `<think> ... </think> <answer> ... </answer>` (0 searches).
2. `rag_single` : Retrieve top-k passages once with the original question, prepend
                  `<information>...</information>`, then answer in 1 turn.
3. `search_r1`  : Full multi-turn interleaved `<think> -> <search> -> <information> -> <answer>`
                  rollout loop (Search-R1 Algorithm 1) up to `max_turns`.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Literal, Optional, Protocol, Sequence
import urllib.request

from src.retriever.protocol import (
    SEARCH_R1_SYSTEM_PROMPT,
    build_search_r1_prompt,
    format_information_block,
    parse_llm_action,
    postprocess_prediction,
)
from src.rewards.qa_rewards import RewardConfig, compute_score_detailed, extract_gold_targets

EvalMode = Literal["direct", "rag_single", "search_r1"]

DIRECT_SYSTEM_PROMPT = (
    "You are a helpful reasoning assistant. Answer the user's question accurately.\n"
    "First reason concisely inside <think> and </think>, then provide ONLY the final "
    "concise entity or short phrase inside <answer> and </answer>."
)

SINGLE_RAG_SYSTEM_PROMPT = (
    "You are a helpful reasoning assistant. Use the retrieved passages inside "
    "<information> and </information> to answer the user's question accurately.\n"
    "First reason concisely inside <think> and </think>, then provide ONLY the final "
    "concise entity or short phrase inside <answer> and </answer>."
)


class GenerationBackend(Protocol):
    """Minimal text-continuation interface for single-turn or multi-turn rollouts."""

    def generate(self, prompt_text: str, stop_sequences: Sequence[str], max_new_tokens: int) -> str:
        ...


class CallableBackend:
    """In-memory deterministic generation backend for offline smoke tests & pytest."""

    def __init__(self, fn: Callable[[str, Sequence[str], int], str]) -> None:
        self._fn = fn

    def generate(self, prompt_text: str, stop_sequences: Sequence[str], max_new_tokens: int = 512) -> str:
        return self._fn(prompt_text, stop_sequences, max_new_tokens)


class OpenAICompatBackend:
    """Zero-dependency HTTP client for a local `vLLM` / SGLang `/v1/completions` server."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8001/v1",
        model: str = "Qwen/Qwen3-4B",
        temperature: float = 0.0,
        timeout_sec: float = 60.0,
        bypass_proxy: bool = True,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = float(temperature)
        self.timeout_sec = float(timeout_sec)
        handlers = [urllib.request.ProxyHandler({})] if bypass_proxy else []
        self._opener = urllib.request.build_opener(*handlers)

    def generate(self, prompt_text: str, stop_sequences: Sequence[str], max_new_tokens: int = 512) -> str:
        payload = {
            "model": self.model,
            "prompt": prompt_text,
            "max_tokens": int(max_new_tokens),
            "temperature": self.temperature,
            "stop": list(stop_sequences),
            # In vLLM, `include_stop_str_in_output=True` preserves closing `</search>` / `</answer>` tags!
            "include_stop_str_in_output": True,
        }
        req = urllib.request.Request(
            f"{self.base_url}/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self._opener.open(req, timeout=self.timeout_sec) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        text = str(body["choices"][0]["text"])
        # If the server stripped the stop sequence, re-attach `</search>` or `</answer>` when unambiguous
        finish_stop = body["choices"][0].get("stop_reason")
        if isinstance(finish_stop, str) and finish_stop in stop_sequences and not text.endswith(finish_stop):
            text += finish_stop
        return text


class HFTransformersBackend:
    """Direct HuggingFace `transformers` backend for `1 x RTX 3090` (BF16, ~8GB VRAM for Qwen3-4B)."""

    def __init__(
        self,
        model_name_or_path: str = "Qwen/Qwen3-4B",
        device: str = "cuda",
        torch_dtype: str = "bfloat16",
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            torch_dtype=dtype_map.get(torch_dtype, torch.bfloat16),
            device_map=device,
            trust_remote_code=True,
        )
        self.model.eval()

    def generate(self, prompt_text: str, stop_sequences: Sequence[str], max_new_tokens: int = 512) -> str:
        from transformers import StoppingCriteria, StoppingCriteriaList

        torch = self._torch
        tokenizer = self.tokenizer

        class _SubstrStopCriteria(StoppingCriteria):
            def __init__(self, prompt_len: int, stops: Sequence[str]) -> None:
                super().__init__()
                self.prompt_len = prompt_len
                self.stops = list(stops)

            def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> bool:
                del scores, kwargs
                gen_ids = input_ids[0, self.prompt_len :]
                if gen_ids.numel() == 0:
                    return False
                # Decode only the tail window for fast tag detection
                tail_ids = gen_ids[-24:]
                tail_text = tokenizer.decode(tail_ids, skip_special_tokens=False)
                return any(stop_str in tail_text for stop_str in self.stops)

        inputs = tokenizer(prompt_text, return_tensors="pt").to(self.model.device)
        prompt_len = int(inputs["input_ids"].shape[1])
        criteria = StoppingCriteriaList([_SubstrStopCriteria(prompt_len, stop_sequences)])

        with torch.no_grad():
            out_ids = self.model.generate(
                **inputs,
                max_new_tokens=int(max_new_tokens),
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=tokenizer.eos_token_id,
                stopping_criteria=criteria,
            )
        new_tokens = out_ids[0, prompt_len:]
        return tokenizer.decode(new_tokens, skip_special_tokens=False)


def _extract_question_and_targets(record: Dict[str, Any]) -> tuple[str, List[str], str]:
    """Support both `veRL` records and raw `{question, answers}` JSONL items."""
    extra = record.get("extra_info", {})
    question = ""
    if isinstance(extra, dict) and extra.get("question"):
        question = str(extra["question"]).strip()
    elif "question" in record:
        question = str(record["question"]).strip()
    elif isinstance(record.get("prompt"), list) and record["prompt"]:
        content = str(record["prompt"][-1].get("content", ""))
        if "Question:" in content:
            question = content.split("Question:", 1)[1].strip()
        else:
            question = content.strip()

    if "reward_model" in record and isinstance(record["reward_model"], dict):
        gt = record["reward_model"].get("ground_truth", {})
        targets = extract_gold_targets(gt)
    else:
        targets = extract_gold_targets(record.get("answers", record.get("answer", [])))

    source = str(record.get("data_source", "qa"))
    return question, targets, source


def _format_qwen_chat_prompt(user_prompt: str, enable_thinking_tag_prefix: bool = False) -> str:
    """Wrap user prompt in Qwen ChatML markers so continuation backends behave consistently."""
    assistant_prefix = "<think>" if enable_thinking_tag_prefix else ""
    return (
        f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n{assistant_prefix}"
    )


@dataclass
class SampleEvalResult:
    """Detailed evaluation diagnostics for a single QA example."""

    index: int
    data_source: str
    mode: EvalMode
    question: str
    gold_targets: List[str]
    extracted_answer: Optional[str]
    em: float
    f1: float
    composite_score: float
    num_searches: int
    duplicate_searches: int
    strict_format: bool
    fabricated_info: bool
    latency_ms: float
    trajectory_text: str


@dataclass
class EvalSummary:
    """Dataset-level aggregated metrics across `N` evaluated QA samples."""

    mode: EvalMode
    num_samples: int
    em: float
    f1: float
    composite_score: float
    avg_searches: float
    duplicate_search_rate: float
    strict_format_rate: float
    fabricated_info_rate: float
    avg_latency_ms: float


def run_single_example(
    question: str,
    gold_targets: Sequence[str],
    backend: GenerationBackend,
    mode: EvalMode = "search_r1",
    retriever: Optional[Any] = None,
    topk: int = 3,
    max_turns: int = 4,
    max_new_tokens_per_turn: int = 1024,
    use_chatml_wrapper: bool = True,
    reward_config: RewardConfig = RewardConfig(),
    index: int = 0,
    data_source: str = "qa",
) -> SampleEvalResult:
    """Execute one evaluation sample under `direct`, `rag_single`, or `search_r1`."""
    t0 = time.perf_counter()

    if mode == "direct":
        user_text = f"{DIRECT_SYSTEM_PROMPT}\n\nQuestion: {question.strip()}\n"
        prompt = _format_qwen_chat_prompt(user_text) if use_chatml_wrapper else f"{user_text}Assistant: "
        raw_gen = backend.generate(prompt, stop_sequences=["</answer>"], max_new_tokens=max_new_tokens_per_turn)
        assistant_trace = postprocess_prediction(raw_gen)

    elif mode == "rag_single":
        if retriever is None:
            raise ValueError("`retriever` is required when `mode='rag_single'`.")
        docs = retriever.search(question, topk=topk, return_scores=True)
        info_block = format_information_block(docs).strip()
        user_text = f"{SINGLE_RAG_SYSTEM_PROMPT}\n\n{info_block}\n\nQuestion: {question.strip()}\n"
        prompt = _format_qwen_chat_prompt(user_text) if use_chatml_wrapper else f"{user_text}Assistant: "
        raw_gen = backend.generate(prompt, stop_sequences=["</answer>"], max_new_tokens=max_new_tokens_per_turn)
        assistant_trace = postprocess_prediction(raw_gen)

    elif mode == "search_r1":
        if retriever is None:
            raise ValueError("`retriever` is required when `mode='search_r1'`.")
        user_text = build_search_r1_prompt(question, mode="instruct")
        running_prompt = _format_qwen_chat_prompt(user_text) if use_chatml_wrapper else (
            f"{SEARCH_R1_SYSTEM_PROMPT}\n\nQuestion: {question.strip()}\nAssistant: "
        )
        assistant_chunks: List[str] = []

        for turn_idx in range(max_turns):
            is_last_turn = turn_idx == (max_turns - 1)
            stops = ["</answer>"] if is_last_turn else ["</search>", "</answer>"]
            raw_turn = backend.generate(
                running_prompt,
                stop_sequences=stops,
                max_new_tokens=max_new_tokens_per_turn,
            )
            action = parse_llm_action(raw_turn)
            assistant_chunks.append(action.truncated_response)
            running_prompt += action.truncated_response

            if action.action_type == "answer":
                break
            if action.action_type == "search" and not is_last_turn:
                docs = retriever.search(action.content, topk=topk, return_scores=True)
                obs_text = format_information_block(docs)
                assistant_chunks.append(obs_text)
                running_prompt += obs_text
            else:
                # Model failed to emit a valid `<search>` or `<answer>` (e.g. `<think>` truncated).
                # Append a plain-text continuation nudge to `running_prompt` ONLY (never inject fake
                # `<information>` tags into `assistant_chunks`, which would cause false-positive
                # `fabricated_info` detections in `analyze_trajectory`!).
                if not is_last_turn:
                    running_prompt += (
                        "\n</think>\nPlease output either a concise <search>query</search> "
                        "or your final <answer>answer</answer>.\n"
                    )
        assistant_trace = "".join(assistant_chunks)

    else:
        raise ValueError(f"Unsupported evaluation mode: {mode!r}")

    latency_ms = (time.perf_counter() - t0) * 1000.0
    metrics = compute_score_detailed(assistant_trace, gold_targets, config=reward_config)
    parsed_final = compute_extracted_answer(assistant_trace)

    return SampleEvalResult(
        index=index,
        data_source=data_source,
        mode=mode,
        question=question,
        gold_targets=list(gold_targets),
        extracted_answer=parsed_final,
        em=float(metrics["em"]),
        f1=float(metrics["f1"]),
        composite_score=float(metrics["score"]),
        num_searches=int(metrics["num_searches"]),
        duplicate_searches=int(metrics["duplicate_searches"]),
        strict_format=bool(metrics["strict_format"]),
        fabricated_info=bool(metrics["fabricated_info"]),
        latency_ms=round(latency_ms, 2),
        trajectory_text=assistant_trace,
    )


def compute_extracted_answer(assistant_trace: str) -> Optional[str]:
    from src.rewards.qa_rewards import analyze_trajectory

    return analyze_trajectory(assistant_trace).extracted_answer


def _print_running_progress(mode: str, results: Sequence[SampleEvalResult], total_count: int) -> None:
    done = len(results)
    if done == 0:
        return
    cur_em = sum(r.em for r in results) / done
    cur_f1 = sum(r.f1 for r in results) / done
    cur_s = sum(r.num_searches for r in results) / done
    cur_ms = sum(r.latency_ms for r in results) / done
    print(
        f"[{mode.upper()} {done}/{total_count}] "
        f"running_EM={cur_em:.4f} | running_F1={cur_f1:.4f} | "
        f"avg_searches={cur_s:.2f} | avg_latency_ms={cur_ms:.1f}",
        flush=True,
    )


def evaluate_dataset(
    records: Sequence[Dict[str, Any]],
    backend: GenerationBackend,
    mode: EvalMode = "search_r1",
    retriever: Optional[Any] = None,
    topk: int = 3,
    max_turns: int = 4,
    max_new_tokens_per_turn: int = 1024,
    use_chatml_wrapper: bool = True,
    output_jsonl: Optional[Path | str] = None,
    log_every: int = 0,
    num_workers: int = 1,
) -> tuple[EvalSummary, List[SampleEvalResult]]:
    """Run evaluation across a dataset split (supports concurrent requests for `vllm` backend)."""
    if not records:
        raise ValueError("Cannot evaluate an empty record list.")

    total_count = len(records)

    def _eval_one(idx_rec: tuple[int, Dict[str, Any]]) -> SampleEvalResult:
        idx, rec = idx_rec
        question, targets, source = _extract_question_and_targets(rec)
        return run_single_example(
            question=question,
            gold_targets=targets,
            backend=backend,
            mode=mode,
            retriever=retriever,
            topk=topk,
            max_turns=max_turns,
            max_new_tokens_per_turn=max_new_tokens_per_turn,
            use_chatml_wrapper=use_chatml_wrapper,
            index=idx,
            data_source=source,
        )

    if num_workers <= 1:
        results: List[SampleEvalResult] = []
        for idx, rec in enumerate(records):
            results.append(_eval_one((idx, rec)))
            done = len(results)
            if log_every > 0 and (done % log_every == 0 or done == total_count):
                _print_running_progress(mode, results, total_count)
    else:
        ordered: List[Optional[SampleEvalResult]] = [None] * total_count
        completed_list: List[SampleEvalResult] = []
        with ThreadPoolExecutor(max_workers=num_workers) as pool:
            futures = {pool.submit(_eval_one, (idx, rec)): idx for idx, rec in enumerate(records)}
            for fut in as_completed(futures):
                res = fut.result()
                ordered[res.index] = res
                completed_list.append(res)
                done = len(completed_list)
                if log_every > 0 and (done % log_every == 0 or done == total_count):
                    _print_running_progress(mode, completed_list, total_count)
        results = [r for r in ordered if r is not None]

    n = len(results)
    summary = EvalSummary(
        mode=mode,
        num_samples=n,
        em=round(sum(r.em for r in results) / n, 4),
        f1=round(sum(r.f1 for r in results) / n, 4),
        composite_score=round(sum(r.composite_score for r in results) / n, 4),
        avg_searches=round(sum(r.num_searches for r in results) / n, 3),
        duplicate_search_rate=round(sum(1 for r in results if r.duplicate_searches > 0) / n, 4),
        strict_format_rate=round(sum(1 for r in results if r.strict_format) / n, 4),
        fabricated_info_rate=round(sum(1 for r in results if r.fabricated_info) / n, 4),
        avg_latency_ms=round(sum(r.latency_ms for r in results) / n, 2),
    )

    if output_jsonl is not None:
        out_path = Path(output_jsonl)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as fh:
            fh.write(json.dumps({"summary": asdict(summary)}, ensure_ascii=False) + "\n")
            for r in results:
                fh.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")

    return summary, results
