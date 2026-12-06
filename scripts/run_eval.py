#!/usr/bin/env python3
"""Run Stage 2 / Post-RL evaluations (`direct`, `rag_single`, `search_r1`).

Runnable at zero cost on a single 24GB RTX 3090 (`--backend hf` or `--backend vllm`)
or offline on CPU (`--backend mock_demo`) to verify end-to-end metrics & JSONL logging.

Examples:
    # 1. Instant offline verification on sample_qa.jsonl
    python scripts/run_eval.py --backend mock_demo --mode search_r1

    # 2. Evaluate Qwen3-4B baselines on 1 x RTX 3090 via HuggingFace transformers
    python scripts/run_eval.py --backend hf --model Qwen/Qwen3-4B \
        --dataset data/processed/val.parquet --corpus data/processed/wiki_subcorpus.jsonl \
        --mode all --output-dir outputs/eval_qwen3_4b_zero_shot

    # 3. Fast evaluation against a local vLLM server (`vllm serve Qwen/Qwen3-4B --port 8001`)
    python scripts/run_eval.py --backend vllm --vllm-url http://127.0.0.1:8001/v1 \
        --model Qwen/Qwen3-4B --dataset data/processed/val.parquet \
        --retriever-url http://127.0.0.1:8000 --mode search_r1
"""

from __future__ import annotations

from dataclasses import asdict
import argparse
import json
from pathlib import Path
import sys
from typing import List, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.eval import (
    CallableBackend,
    EvalMode,
    HFTransformersBackend,
    OpenAICompatBackend,
    evaluate_dataset,
    load_dataset_records,
)
from src.retriever import BM25Index, HTTPRetrieverClient, LocalRetrieverClient


def _build_mock_demo_backend() -> CallableBackend:
    """Rule-based multi-hop mock agent over `data/sample_qa.jsonl` for offline verification."""

    def _mock_gen(prompt: str, stops: Sequence[str], max_new_tokens: int) -> str:
        del stops, max_new_tokens
        # Extract ONLY the original Question line so retrieved <information> docs never cross-trigger rules!
        q_after = prompt.split("Question:", 1)[-1] if "Question:" in prompt else prompt
        question_line = q_after.splitlines()[0].strip()
        assistant_tail = prompt.split("<|im_start|>assistant")[-1] if "<|im_start|>assistant" in prompt else prompt
        visible_evidence = prompt  # includes <information> blocks in both rag_single and search_r1

        if "director of Inception" in question_line:
            if "University College London" not in visible_evidence:
                return "<think> Find who directed Inception and his alma mater. </think>\n<search> Inception director Christopher Nolan university </search>"
            if "1826" not in visible_evidence:
                return "<think> Nolan attended UCL. Now check when UCL was founded. </think>\n<search> University College London founded year </search>"
            return "<think> UCL was founded in 1826. </think>\n<answer> 1826 </answer>"

        if "scientific consultant of Interstellar" in question_line:
            if "Kip Thorne" not in visible_evidence:
                return "<think> Find Interstellar scientific consultant. </think>\n<search> Interstellar scientific consultant </search>"
            if "2017" not in visible_evidence:
                return "<think> Check Kip Thorne Nobel Prize year. </think>\n<search> Kip Thorne Nobel Prize in Physics year </search>"
            return "<think> Kip Thorne won in 2017. </think>\n<answer> 2017 </answer>"

        if "director of Parasite" in question_line:
            if "Yonsei University" not in visible_evidence:
                return "<think> Check who directed Parasite and his university. </think>\n<search> Parasite director Bong Joon-ho sociology university </search>"
            if "1885" not in visible_evidence:
                return "<think> Check when Yonsei University was founded. </think>\n<search> Yonsei University founded year </search>"
            return "<think> Yonsei University traces its origins to April 1885. </think>\n<answer> 1885 </answer>"

        if "Sentinel-1" in question_line:
            if "European Space Agency" not in visible_evidence:
                return "<think> Find agency operating Sentinel-1. </think>\n<search> Sentinel-1 agency </search>"
            if "Paris" not in visible_evidence:
                return "<think> Find headquarters of European Space Agency. </think>\n<search> European Space Agency headquarters city </search>"
            return "<think> ESA headquarters is in Paris. </think>\n<answer> Paris </answer>"

        if "Alan Turing" in question_line:
            if "Bletchley Park" not in visible_evidence:
                return "<think> Check WWII codebreaking centre where Alan Turing worked. </think>\n<search> Alan Turing Second World War codebreaking centre </search>"
            if "Buckinghamshire" not in visible_evidence:
                return "<think> Check which county Bletchley Park is in. </think>\n<search> Bletchley Park county England </search>"
            return "<think> Bletchley Park is in Buckinghamshire. </think>\n<answer> Buckinghamshire </answer>"

        if "Group Relative Policy Optimization" in question_line:
            if "DeepSeekMath" not in visible_evidence:
                return "<think> Search paper introducing GRPO. </think>\n<search> Group Relative Policy Optimization GRPO paper </search>"
            return "<think> DeepSeekMath introduced GRPO. </think>\n<answer> DeepSeekMath </answer>"

        if "masks out externally retrieved" in question_line:
            if "Retrieved Token Masking" not in visible_evidence:
                return "<think> Search stabilization mechanism in Search-R1. </think>\n<search> Search-R1 masks externally retrieved information tokens </search>"
            return "<think> It is Retrieved Token Masking. </think>\n<answer> Retrieved Token Masking </answer>"

        if "Joshua Ainslie" in question_line:
            if "Grouped-Query Attention" not in visible_evidence:
                return "<think> Search Joshua Ainslie attention mechanism. </think>\n<search> Joshua Ainslie query heads groups key value head </search>"
            return "<think> Grouped-Query Attention (GQA). </think>\n<answer> Grouped-Query Attention </answer>"

        del assistant_tail
        return "<think> Guessing unknown answer. </think>\n<answer> Unknown </answer>"

    return CallableBackend(_mock_gen)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Direct / Single-turn RAG / Multi-turn Search-R1.")
    parser.add_argument("--backend", choices=["mock_demo", "vllm", "hf"], default="mock_demo")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-4B")
    parser.add_argument("--vllm-url", type=str, default="http://127.0.0.1:8001/v1")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dataset", type=Path, default=REPO_ROOT / "data" / "sample_qa.jsonl")
    parser.add_argument("--corpus", type=Path, default=REPO_ROOT / "data" / "sample_corpus.jsonl")
    parser.add_argument("--retriever-url", type=str, default="", help="Optional HTTP `/retrieve` endpoint.")
    parser.add_argument("--mode", choices=["direct", "rag_single", "search_r1", "all"], default="search_r1")
    parser.add_argument("--topk", type=int, default=3)
    parser.add_argument("--max-turns", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--num-workers", type=int, default=1, help="Concurrent worker threads (set 16-32 with --backend vllm).")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "outputs" / "eval")
    args = parser.parse_args()

    records = load_dataset_records(args.dataset, max_samples=args.max_samples)
    modes: List[EvalMode] = (
        ["direct", "rag_single", "search_r1"] if args.mode == "all" else [args.mode]  # type: ignore[list-item]
    )

    retriever = None
    if any(m in ("rag_single", "search_r1") for m in modes):
        if args.retriever_url:
            retriever = HTTPRetrieverClient(base_url=args.retriever_url, default_topk=args.topk)
        else:
            bm25 = BM25Index.from_jsonl(args.corpus, cache_size=4096)
            retriever = LocalRetrieverClient(bm25, default_topk=args.topk)

    if args.backend == "mock_demo":
        backend = _build_mock_demo_backend()
    elif args.backend == "vllm":
        backend = OpenAICompatBackend(base_url=args.vllm_url, model=args.model)
    else:
        backend = HFTransformersBackend(model_name_or_path=args.model, device=args.device)

    for m in modes:
        out_file = args.output_dir / f"{m}_results.jsonl"
        summary, _ = evaluate_dataset(
            records=records,
            backend=backend,
            mode=m,
            retriever=retriever,
            topk=args.topk,
            max_turns=args.max_turns,
            max_new_tokens_per_turn=args.max_new_tokens,
            output_jsonl=out_file,
            log_every=args.log_every,
            num_workers=args.num_workers,
        )
        print(f"[{m.upper()}] {json.dumps(asdict(summary), ensure_ascii=False)}")


if __name__ == "__main__":
    main()
