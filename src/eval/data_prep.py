"""Dataset conversion utilities for veRL + Search-R1 Parquet & JSONL formats.

Transforms raw QA datasets (local JSONL, HuggingFace `hotpot_qa`, `nq_open`) into:
1. `veRL` RLVR training/validation records:
   `{data_source, prompt, ability, reward_model: {style: 'rule', ground_truth: {target: [...]}}, extra_info}`
2. Self-contained Search-R1 BM25 JSONL passage corpora:
   `{"id": "doc_...", "contents": "\"Title\"\nBody text..."}`
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Literal, Optional, Sequence, Tuple

from src.retriever.protocol import build_search_r1_prompt


def build_verl_qa_record(
    question: str,
    answers: Sequence[str],
    data_source: str = "hotpotqa",
    split: str = "train",
    index: int = 0,
    prompt_mode: Literal["instruct", "base"] = "instruct",
    extra_fields: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build a single `veRL`-compatible RLVR QA record."""
    clean_q = question.strip()
    if not clean_q:
        raise ValueError("Question must be non-empty.")

    clean_targets = [str(a).strip() for a in answers if a is not None and str(a).strip()]
    if not clean_targets:
        raise ValueError(f"Question {clean_q!r} must have at least one non-empty gold target.")

    formatted_prompt = build_search_r1_prompt(clean_q, mode=prompt_mode)
    if prompt_mode == "instruct":
        prompt_field: Any = [{"role": "user", "content": formatted_prompt}]
    else:
        prompt_field = formatted_prompt

    extra_info: Dict[str, Any] = {
        "split": split,
        "index": int(index),
        "question": clean_q,
    }
    if extra_fields:
        extra_info.update(extra_fields)

    return {
        "data_source": data_source,
        "prompt": prompt_field,
        "ability": "fact-reasoning",
        "reward_model": {
            "style": "rule",
            "ground_truth": {
                "target": clean_targets,
            },
        },
        "extra_info": extra_info,
    }


def convert_raw_qa_list(
    raw_items: Iterable[Dict[str, Any]],
    default_data_source: str = "hotpotqa",
    split: str = "train",
    prompt_mode: Literal["instruct", "base"] = "instruct",
) -> List[Dict[str, Any]]:
    """Convert raw dicts (`{question, answers|answer, ...}`) into `veRL` records."""
    records: List[Dict[str, Any]] = []
    for idx, item in enumerate(raw_items):
        question = str(item.get("question", "")).strip()
        raw_ans = item.get("answers", item.get("answer", item.get("target", [])))
        if isinstance(raw_ans, str):
            answers = [raw_ans]
        elif isinstance(raw_ans, Iterable):
            answers = [str(x) for x in raw_ans]
        else:
            answers = [str(raw_ans)]

        source = str(item.get("data_source", default_data_source))
        extra: Dict[str, Any] = {}
        if "id" in item:
            extra["sample_id"] = str(item["id"])
        if "hop_type" in item:
            extra["hop_type"] = str(item["hop_type"])
        if "type" in item:
            extra["question_type"] = str(item["type"])
        if "level" in item:
            extra["level"] = str(item["level"])

        records.append(
            build_verl_qa_record(
                question=question,
                answers=answers,
                data_source=source,
                split=split,
                index=idx,
                prompt_mode=prompt_mode,
                extra_fields=extra,
            )
        )
    return records


def extract_hotpotqa_passages(example: Dict[str, Any]) -> List[Tuple[str, str]]:
    """Extract `(title, paragraph_text)` pairs from a HotpotQA `context` object."""
    ctx = example.get("context", {})
    pairs: List[Tuple[str, str]] = []

    # HuggingFace `hotpot_qa` format: `{"title": [...], "sentences": [[...], ...]}`
    if isinstance(ctx, dict) and "title" in ctx and "sentences" in ctx:
        titles = ctx.get("title", [])
        sent_lists = ctx.get("sentences", [])
        for title, sents in zip(titles, sent_lists):
            clean_title = str(title).strip()
            if isinstance(sents, list):
                body = " ".join(str(s).strip() for s in sents if str(s).strip())
            else:
                body = str(sents).strip()
            if clean_title and body:
                pairs.append((clean_title, body))
    # Original JSON format: `[[title, [sent1, sent2, ...]], ...]`
    elif isinstance(ctx, list):
        for entry in ctx:
            if isinstance(entry, (list, tuple)) and len(entry) == 2:
                clean_title = str(entry[0]).strip()
                sents = entry[1]
                body = (
                    " ".join(str(s).strip() for s in sents if str(s).strip())
                    if isinstance(sents, list)
                    else str(sents).strip()
                )
                if clean_title and body:
                    pairs.append((clean_title, body))
    return pairs


def deduplicate_corpus_passages(
    title_body_pairs: Iterable[Tuple[str, str]],
    prefix: str = "wiki",
) -> List[Dict[str, str]]:
    """Deduplicate `(title, body)` pairs into Search-R1 `{"id", "contents"}` JSONL items."""
    seen_hashes = set()
    docs: List[Dict[str, str]] = []
    for title, body in title_body_pairs:
        clean_title = " ".join(str(title).split())
        clean_body = " ".join(str(body).split())
        if not clean_title or not clean_body:
            continue
        digest = hashlib.sha1(f"{clean_title}\t{clean_body}".encode("utf-8")).hexdigest()[:16]
        if digest in seen_hashes:
            continue
        seen_hashes.add(digest)
        doc_id = f"{prefix}_{len(docs):06d}"
        docs.append(
            {
                "id": doc_id,
                "contents": f'"{clean_title}"\n{clean_body}',
            }
        )
    return docs


def save_corpus_jsonl(docs: Sequence[Dict[str, str]], output_path: Path | str) -> Path:
    """Write Search-R1 compatible JSONL passage corpus."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for item in docs:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
    return out


def save_verl_dataset(
    records: Sequence[Dict[str, Any]],
    output_path: Path | str,
    also_save_jsonl: bool = True,
    allow_jsonl_fallback: bool = False,
) -> Path:
    """Save `veRL` records to `.parquet` (with optional `.jsonl` mirror or fallback)."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    jsonl_path = out.with_suffix(".jsonl") if out.suffix.lower() == ".parquet" else out
    if also_save_jsonl or out.suffix.lower() == ".jsonl":
        with jsonl_path.open("w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if out.suffix.lower() == ".jsonl":
            return jsonl_path

    try:
        import pandas as pd

        df = pd.DataFrame(list(records))
        df.to_parquet(out, index=False)
        return out
    except Exception as exc:
        if allow_jsonl_fallback:
            return jsonl_path
        raise RuntimeError(
            f"Failed to write Parquet file {out} ({exc}). "
            "Install `pyarrow` (`pip install pyarrow`) on the training environment, "
            "or pass `--allow-jsonl-fallback` for local inspection."
        ) from exc


def load_dataset_records(path: Path | str, max_samples: Optional[int] = None) -> List[Dict[str, Any]]:
    """Load `veRL` records or raw QA records from `.parquet` or `.jsonl`."""
    src = Path(path)
    if not src.exists():
        raise FileNotFoundError(f"Dataset file not found: {src}")

    records: List[Dict[str, Any]] = []
    if src.suffix.lower() == ".parquet":
        import pandas as pd

        df = pd.read_parquet(src)
        if max_samples is not None:
            df = df.head(max_samples)
        records = df.to_dict(orient="records")
    else:
        with src.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                records.append(json.loads(line))
                if max_samples is not None and len(records) >= max_samples:
                    break
    return records
