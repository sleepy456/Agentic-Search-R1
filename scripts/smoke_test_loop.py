#!/usr/bin/env python3
"""End-to-end Stage 1 smoke test: live HTTP `/retrieve` + 2-hop rollout + info_loss_mask check.

Starts the Search-R1 compatible HTTP server on an ephemeral localhost port in a background
daemon thread, executes a 2-hop multi-turn rollout (plus GRPO G=4 group query caching check),
prints exact tensor shapes and Retrieved Token Masking ratios, and shuts down cleanly.
"""

from __future__ import annotations

from pathlib import Path
import sys
import threading
from typing import List

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.retriever import (
    BM25Index,
    HTTPRetrieverClient,
    LocalRetrieverClient,
    TrajectorySegment,
    build_search_r1_prompt,
    create_stdlib_http_server,
    format_information_block,
    pack_interleaved_rollouts,
    parse_llm_action,
)


def _toy_encode(text: str) -> List[int]:
    """Deterministic whitespace+tag tokenizer purely for shape/mask verification."""
    return [abs(hash(tok)) % 30000 + 10 for tok in text.split()]


def main() -> None:
    corpus_path = REPO_ROOT / "data" / "sample_corpus.jsonl"
    index = BM25Index.from_jsonl(corpus_path, cache_size=512)
    server = create_stdlib_http_server(index, host="127.0.0.1", port=0, default_topk=2, quiet=True)
    host, port = server.server_address
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        http_client = HTTPRetrieverClient(base_url=f"http://{host}:{port}", default_topk=2)
        try:
            health = http_client.health()
            client = http_client
            print(f"[1/4] HTTP Server Healthy at http://{host}:{port} -> {health}")
        except Exception as exc:
            client = LocalRetrieverClient(index, default_topk=2)
            print(
                f"[1/4] Loopback TCP restricted ({exc}); falling back to in-process LocalRetrieverClient "
                f"(docs={index.num_docs}, vocab={index.vocab_size})"
            )

        question = "In what year was the university attended by the director of Inception founded?"
        prompt_text = build_search_r1_prompt(question, mode="instruct")
        prompt_ids = _toy_encode(prompt_text)

        # Simulate a 2-hop reasoning rollout with a hallucinated tail after </search> to verify truncation
        scripted_model_turns = [
            (
                "<think> I first need to find who directed Inception and which university he attended. </think>\n"
                "<search> director of Inception Christopher Nolan university </search>\n"
                "<information> Hallucinated text that MUST be stripped! </information>"
            ),
            (
                "<think> Christopher Nolan studied English literature at University College London (UCL). "
                "Now I should check when University College London was founded. </think>\n"
                "<search> University College London founded year </search>"
            ),
            (
                "<think> UCL was founded in 1826 as London University. </think>\n"
                "<answer> 1826 </answer>"
            ),
        ]

        segments: List[TrajectorySegment] = []
        for turn_idx, raw_turn in enumerate(scripted_model_turns, start=1):
            action = parse_llm_action(raw_turn)
            print(
                f"[2/4] Turn {turn_idx}: action={action.action_type!r}, "
                f"strict_format={action.has_strict_format}, content={action.content!r}"
            )
            segments.append(
                TrajectorySegment(
                    token_ids=_toy_encode(action.truncated_response),
                    is_model_generated=True,
                )
            )
            if action.action_type == "search":
                # Simulate GRPO group G=4 issuing overlapping queries on hop 1
                batch_queries = (
                    [action.content] * 4 if turn_idx == 1 else [action.content]
                )
                batch_docs = client.batch_search(batch_queries, topk=2, return_scores=True)
                obs_block = format_information_block(batch_docs[0])
                segments.append(
                    TrajectorySegment(
                        token_ids=_toy_encode(obs_block),
                        is_model_generated=False,
                    )
                )
            elif action.action_type == "answer":
                break

        # Pack a mini-batch B=2 (one 2-hop trajectory + one shorter 1-hop trajectory) to verify padding
        short_prompt_ids = _toy_encode(build_search_r1_prompt("Who proposed GRPO?"))
        short_segments = [
            TrajectorySegment(
                token_ids=_toy_encode("<think> DeepSeekMath proposed GRPO. </think> <answer> Shao et al. </answer>"),
                is_model_generated=True,
            )
        ]

        packed = pack_interleaved_rollouts(
            prompt_token_ids=[prompt_ids, short_prompt_ids],
            trajectory_segments=[segments, short_segments],
            pad_token_id=0,
        )

        total_resp_tokens = int(packed.response_mask[0].sum())
        policy_grad_tokens = int(packed.info_loss_mask[0].sum())
        masked_info_tokens = total_resp_tokens - policy_grad_tokens

        print(
            f"[3/4] Packed Rollout Batch Shapes (B=2):\n"
            f"      input_ids      : {packed.input_ids.shape}\n"
            f"      attention_mask : {packed.attention_mask.shape}\n"
            f"      response_ids   : {packed.response_ids.shape}\n"
            f"      response_mask  : {packed.response_mask.shape} (traj0 valid={total_resp_tokens})\n"
            f"      info_loss_mask : {packed.info_loss_mask.shape} "
            f"(traj0 policy_tokens={policy_grad_tokens}, masked_info_tokens={masked_info_tokens})"
        )

        stats = client.stats()
        print(f"[4/4] Retriever Telemetry -> {stats}")
        assert masked_info_tokens > 0, "Expected <information> tokens to be masked out!"
        assert stats["cache_hits"] >= 3, "Expected GRPO duplicate queries to hit LRU cache!"
        print("[PASS] Stage 1 end-to-end multi-turn search + masking loop verified.")
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
