#!/usr/bin/env python3
"""Prepare veRL RLVR Parquet/JSONL datasets and self-contained BM25 corpora.

Supports two execution modes:
1. `--source demo`: Converts `data/sample_qa.jsonl` into `data/processed/demo_train.parquet`
   (or `.jsonl` fallback if `pyarrow` is absent) for instant offline pipeline verification.
2. `--source hf`  : Downloads `hotpot_qa` (`distractor`) + optional `nq_open` subsets via
   HuggingFace `datasets`, builds `train.parquet` & `val.parquet` matching `veRL` RLVR schema,
   and extracts all supporting + distractor Wikipedia paragraphs into `data/processed/wiki_subcorpus.jsonl`
   so multi-turn BM25 retrieval works out-of-the-box in <5 seconds without a 60GB index.

Example (on GPU server):
    python scripts/prepare_data.py --source hf --hotpot-train 6000 --hotpot-val 500 --nq-train 4000 --nq-val 500
"""

from __future__ import annotations

import argparse
from pathlib import Path
import random
import sys
from typing import Any, Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.eval.data_prep import (
    build_verl_qa_record,
    convert_raw_qa_list,
    deduplicate_corpus_passages,
    extract_hotpotqa_passages,
    load_dataset_records,
    save_corpus_jsonl,
    save_verl_dataset,
)


def _prepare_demo(output_dir: Path, prompt_mode: str, allow_jsonl_fallback: bool) -> None:
    raw_qa = load_dataset_records(REPO_ROOT / "data" / "sample_qa.jsonl")
    records = convert_raw_qa_list(raw_qa, split="val", prompt_mode=prompt_mode)  # type: ignore[arg-type]
    out_file = save_verl_dataset(
        records,
        output_dir / "demo_val.parquet",
        also_save_jsonl=True,
        allow_jsonl_fallback=allow_jsonl_fallback,
    )
    print(f"[Demo Ready] Saved {len(records)} veRL records -> {out_file}")


def _prepare_hf(
    output_dir: Path,
    hotpot_train: int,
    hotpot_val: int,
    nq_train: int,
    nq_val: int,
    prompt_mode: str,
    seed: int,
    allow_jsonl_fallback: bool,
) -> None:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "HuggingFace `datasets` is required for `--source hf`. "
            "Install via `pip install datasets pyarrow`."
        ) from exc

    rng = random.Random(seed)
    train_records: List[Dict[str, Any]] = []
    val_records: List[Dict[str, Any]] = []
    passage_pairs: List[Tuple[str, str]] = []

    if hotpot_train > 0 or hotpot_val > 0:
        print("[1/3] Loading `hotpotqa/hotpot_qa` (`distractor`) from HuggingFace...")
        hp = load_dataset("hotpotqa/hotpot_qa", "distractor")
        hp_train_ds = hp["train"].shuffle(seed=seed)
        hp_val_ds = hp["validation"].shuffle(seed=seed)

        for idx, ex in enumerate(hp_train_ds.select(range(min(hotpot_train, len(hp_train_ds))))):
            passage_pairs.extend(extract_hotpotqa_passages(ex))
            train_records.append(
                build_verl_qa_record(
                    question=ex["question"],
                    answers=[ex["answer"]],
                    data_source="hotpotqa",
                    split="train",
                    index=len(train_records),
                    prompt_mode=prompt_mode,  # type: ignore[arg-type]
                    extra_fields={"question_type": ex.get("type", ""), "level": ex.get("level", "")},
                )
            )

        for idx, ex in enumerate(hp_val_ds.select(range(min(hotpot_val, len(hp_val_ds))))):
            passage_pairs.extend(extract_hotpotqa_passages(ex))
            val_records.append(
                build_verl_qa_record(
                    question=ex["question"],
                    answers=[ex["answer"]],
                    data_source="hotpotqa",
                    split="val",
                    index=len(val_records),
                    prompt_mode=prompt_mode,  # type: ignore[arg-type]
                    extra_fields={"question_type": ex.get("type", ""), "level": ex.get("level", "")},
                )
            )

    if nq_train > 0 or nq_val > 0:
        print("[2/3] Loading `google-research-datasets/nq_open` from HuggingFace...")
        nq = load_dataset("google-research-datasets/nq_open")
        nq_train_ds = nq["train"].shuffle(seed=seed)
        nq_val_ds = nq["validation"].shuffle(seed=seed)

        for ex in nq_train_ds.select(range(min(nq_train, len(nq_train_ds)))):
            train_records.append(
                build_verl_qa_record(
                    question=ex["question"],
                    answers=ex["answer"],
                    data_source="nq",
                    split="train",
                    index=len(train_records),
                    prompt_mode=prompt_mode,  # type: ignore[arg-type]
                )
            )

        for ex in nq_val_ds.select(range(min(nq_val, len(nq_val_ds)))):
            val_records.append(
                build_verl_qa_record(
                    question=ex["question"],
                    answers=ex["answer"],
                    data_source="nq",
                    split="val",
                    index=len(val_records),
                    prompt_mode=prompt_mode,  # type: ignore[arg-type]
                )
            )

    rng.shuffle(train_records)
    train_path = save_verl_dataset(
        train_records,
        output_dir / "train.parquet",
        also_save_jsonl=True,
        allow_jsonl_fallback=allow_jsonl_fallback,
    )
    val_path = save_verl_dataset(
        val_records,
        output_dir / "val.parquet",
        also_save_jsonl=True,
        allow_jsonl_fallback=allow_jsonl_fallback,
    )
    print(f"[Saved QA] train={len(train_records)} ({train_path}), val={len(val_records)} ({val_path})")

    if passage_pairs:
        docs = deduplicate_corpus_passages(passage_pairs, prefix="wiki")
        corpus_path = save_corpus_jsonl(docs, output_dir / "wiki_subcorpus.jsonl")
        print(f"[3/3] Extracted {len(docs)} deduplicated Wikipedia passages -> {corpus_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare veRL QA Parquet & Search-R1 BM25 corpus.")
    parser.add_argument("--source", choices=["demo", "hf"], default="demo")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "data" / "processed")
    parser.add_argument("--prompt-mode", choices=["instruct", "base"], default="instruct")
    parser.add_argument("--hotpot-train", type=int, default=6000)
    parser.add_argument("--hotpot-val", type=int, default=500)
    parser.add_argument("--nq-train", type=int, default=4000)
    parser.add_argument("--nq-val", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--allow-jsonl-fallback",
        action="store_true",
        help="Fallback to .jsonl if pyarrow is not installed locally.",
    )
    args = parser.parse_args()

    if args.source == "demo":
        _prepare_demo(args.output_dir, args.prompt_mode, args.allow_jsonl_fallback)
    else:
        _prepare_hf(
            output_dir=args.output_dir,
            hotpot_train=args.hotpot_train,
            hotpot_val=args.hotpot_val,
            nq_train=args.nq_train,
            nq_val=args.nq_val,
            prompt_mode=args.prompt_mode,
            seed=args.seed,
            allow_jsonl_fallback=args.allow_jsonl_fallback,
        )


if __name__ == "__main__":
    main()
