# Stage 2 & Stage 3 Pipeline Notes: Data Preparation, Multi-Mode Evaluation & veRL GRPO Training

## 1. Stage 2: RLVR Dataset Schema & Self-Contained Corpus (`src/eval/data_prep.py`)

`veRL` expects RLVR prompts and rule-based verifiers in Parquet format with the following nested structure:

```json
{
  "data_source": "hotpotqa",
  "prompt": [{"role": "user", "content": "You are a helpful reasoning assistant..."}],
  "ability": "fact-reasoning",
  "reward_model": {
    "style": "rule",
    "ground_truth": {"target": ["1826"]}
  },
  "extra_info": {"split": "train", "index": 0, "question": "..."}
}
```

Running `scripts/prepare_data.py --source hf` performs two actions in one pass:
1. Samples stratified training/validation splits from `hotpot_qa` (`distractor`) and `nq_open` into `data/processed/train.parquet` and `data/processed/val.parquet`.
2. Extracts and SHA-1 deduplicates all supporting + distractor Wikipedia paragraphs into `data/processed/wiki_subcorpus.jsonl`, enabling <5s cold-start BM25 indexing without a 60GB FAISS dump.

## 2. Stage 2: Three-Mode Baseline Evaluation on a Single 24GB GPU (`src/eval/evaluator.py`)

Before spending multi-GPU RL compute, `scripts/run_eval.py` benchmarks `Qwen/Qwen3-4B` across three inference modes on `1 x RTX 3090`:

| Mode | Retrieval Policy | Purpose |
| :--- | :--- | :--- |
| `direct` | 0 searches (closed-book `<think>` + `<answer>`) | Measures parametric knowledge baseline |
| `rag_single` | 1 retrieval with raw question prepended as `<information>` | Exposes single-hop retrieval bottleneck on multi-hop bridge questions |
| `search_r1` | Up to `B = 4` iterative `<search>` -> `<information>` turns | Measures zero-shot vs. GRPO-trained multi-hop agentic search |

Tracked metrics per run: `EM`, `Token F1`, `composite_score`, `avg_searches`, `duplicate_search_rate`, `strict_format_rate`, `fabricated_info_rate`, and `avg_latency_ms`.

## 3. Stage 3: Three-Way GRPO Controlled Experiments (`configs/` & `scripts/train_grpo_*.sh`)

Rather than forking `veRL`'s FSDP/vLLM engine, `src/verl_integration/reward_fn.py` plugs directly into `veRL` via `custom_reward_function.path`, isolating two controlled experimental axes on `Qwen3-4B`:

1. **`scripts/train_grpo_baseline_em.sh`** (*Search-R1 Baseline*): `state_masking=True` (`info_loss_mask` enabled) + binary Exact Match (`verl_compute_score_em`).
2. **`scripts/train_grpo_ablation_nomask.sh`** (*Masking Ablation*): `state_masking=False` (computes policy gradient & KL loss over `<information>` tokens) + binary Exact Match.
3. **`scripts/train_grpo_ours_shaped.sh`** (*Ours*): `state_masking=True` + three-component efficiency-shaped reward (`verl_compute_score_shaped`: `0.7*EM + 0.3*F1`, `-0.20` anti-fabrication gate, `+0.05` strict format bonus, `-0.15` Jaccard duplicate query penalty, and 2-hop free search budget).

For Slurm-scheduled HPC clusters (e.g., `4 x A100-80G`), `scripts/slurm_submit.sbatch` co-locates the in-memory BM25 + LRU cache `/retrieve` server on `127.0.0.1:8000` inside the compute node with automatic `/health` readiness polling and `EXIT` cleanup.
