"""Unit tests for Stage 2 (data prep + multi-mode evaluator) and Stage 3 (veRL bridge & config)."""

from __future__ import annotations

from pathlib import Path
import yaml

from src.eval import (
    build_verl_qa_record,
    convert_raw_qa_list,
    deduplicate_corpus_passages,
    evaluate_dataset,
    extract_hotpotqa_passages,
    load_dataset_records,
    save_corpus_jsonl,
    save_verl_dataset,
)
from src.retriever import BM25Index, LocalRetrieverClient
from src.verl_integration import verl_compute_score_em, verl_compute_score_shaped
from scripts.run_eval import _build_mock_demo_backend

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_verl_record_schema_and_hotpot_passage_dedup(tmp_path: Path) -> None:
    rec = build_verl_qa_record(
        question="Who directed Inception?",
        answers=["Christopher Nolan", "Nolan"],
        data_source="hotpotqa",
        split="train",
        index=7,
        prompt_mode="instruct",
    )
    assert rec["data_source"] == "hotpotqa"
    assert rec["ability"] == "fact-reasoning"
    assert isinstance(rec["prompt"], list) and rec["prompt"][0]["role"] == "user"
    assert rec["reward_model"]["style"] == "rule"
    assert rec["reward_model"]["ground_truth"]["target"] == ["Christopher Nolan", "Nolan"]
    assert rec["extra_info"]["index"] == 7

    hotpot_sample = {
        "context": {
            "title": ["Inception", "Christopher Nolan", "Inception"],
            "sentences": [
                ["Inception is a 2010 film.", "Directed by Christopher Nolan."],
                ["Christopher Nolan studied at UCL."],
                ["Inception is a 2010 film.", "Directed by Christopher Nolan."],  # exact duplicate
            ],
        }
    }
    pairs = extract_hotpotqa_passages(hotpot_sample)
    assert len(pairs) == 3
    deduped = deduplicate_corpus_passages(pairs)
    assert len(deduped) == 2

    corpus_file = save_corpus_jsonl(deduped, tmp_path / "mini_corpus.jsonl")
    idx = BM25Index.from_jsonl(corpus_file)
    hits = idx.search("Christopher Nolan UCL", topk=1)
    assert len(hits) == 1
    assert "UCL" in hits[0].document.contents

    out_ds = save_verl_dataset([rec], tmp_path / "train.parquet", allow_jsonl_fallback=True)
    loaded = load_dataset_records(out_ds)
    assert len(loaded) == 1
    assert loaded[0]["reward_model"]["ground_truth"]["target"][0] == "Christopher Nolan"


def test_multimode_evaluator_2hop_vs_1hop(tmp_path: Path) -> None:
    raw_qa = load_dataset_records(REPO_ROOT / "data" / "sample_qa.jsonl")
    verl_records = convert_raw_qa_list(raw_qa, split="val", prompt_mode="instruct")
    bm25 = BM25Index.from_jsonl(REPO_ROOT / "data" / "sample_corpus.jsonl", cache_size=256)
    retriever = LocalRetrieverClient(bm25, default_topk=2)
    backend = _build_mock_demo_backend()

    # 1. Multi-turn Search-R1 solves both 1-hop and 2-hop bridge questions -> EM = 1.0
    s_summary, s_results = evaluate_dataset(
        records=verl_records,
        backend=backend,
        mode="search_r1",
        retriever=retriever,
        topk=2,
        max_turns=4,
        output_jsonl=tmp_path / "search_r1.jsonl",
    )
    assert s_summary.num_samples == 8
    assert s_summary.em == 1.0
    assert s_summary.strict_format_rate == 1.0
    assert s_summary.fabricated_info_rate == 0.0
    assert s_summary.avg_searches >= 1.25
    assert (tmp_path / "search_r1.jsonl").exists()
    assert len(s_results) == 8

    # 2. Single-turn RAG lacks hop-2 entity discovery, so its EM must be strictly lower than multi-turn Search-R1
    rag_summary, _ = evaluate_dataset(
        records=verl_records,
        backend=backend,
        mode="rag_single",
        retriever=retriever,
        topk=2,
    )
    assert 0.25 <= rag_summary.em < s_summary.em


def test_stage3_verl_reward_bridge_and_yaml_config() -> None:
    cfg_path = REPO_ROOT / "configs" / "qwen3_4b_grpo_search.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert cfg["algorithm"]["adv_estimator"] == "grpo"
    assert cfg["actor_rollout_ref"]["rollout"]["n"] == 5
    assert cfg["actor_rollout_ref"]["actor"]["state_masking"] is True
    assert cfg["retriever"]["max_turns"] == 4

    good_traj = (
        "<|im_start|>assistant\n"
        "<think> Check UCL founding year. </think>\n"
        "<search> University College London founded </search>\n"
        "<information>Doc 1(Title: UCL) Founded in 1826.</information>\n"
        "<think> Founded in 1826. </think>\n"
        "<answer> 1826 </answer>"
    )
    assert verl_compute_score_em("hotpotqa", good_traj, {"target": ["1826"]}) == 1.0
    assert verl_compute_score_shaped("hotpotqa", good_traj, {"target": ["1826"]}) == 1.05

    # Partial match gets 0 on strict EM, >0 on shaped reward
    partial_traj = "<think> Close alias. </think>\n<answer> London University 1826 </answer>"
    assert verl_compute_score_em("hotpotqa", partial_traj, {"target": ["1826"]}) == 0.0
    assert verl_compute_score_shaped("hotpotqa", partial_traj, {"target": ["1826"]}) > 0.15


def test_truncated_think_turn_does_not_trigger_false_positive_fabricated_info() -> None:
    """Regression test: if Turn 1 is truncated inside `<think>` without `</search>`, the evaluator's
    recovery nudge must NEVER pollute `trajectory_text` with un-paired `<information>` tags.
    """
    from src.eval import CallableBackend, run_single_example

    bm25 = BM25Index.from_jsonl(REPO_ROOT / "data" / "sample_corpus.jsonl", cache_size=64)
    retriever = LocalRetrieverClient(bm25, default_topk=2)

    calls = {"n": 0}

    def _truncated_then_answer(prompt: str, stops: list[str], max_tok: int) -> str:
        del prompt, stops, max_tok
        calls["n"] += 1
        if calls["n"] == 1:
            return "<think> Rambling long thought that gets cut off before closing tag..."
        return "<think> Short recovery. </think>\n<answer> 1826 </answer>"

    res = run_single_example(
        question="When was UCL founded?",
        gold_targets=["1826"],
        backend=CallableBackend(_truncated_then_answer),
        mode="search_r1",
        retriever=retriever,
        max_turns=3,
    )
    assert res.em == 1.0
    assert res.fabricated_info is False
