"""Automated unit and integration tests for Stage 1 (`src.retriever`)."""

from __future__ import annotations

import json
from pathlib import Path
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest

from src.retriever import (
    BM25Index,
    HTTPRetrieverClient,
    LocalRetrieverClient,
    TrajectorySegment,
    create_stdlib_http_server,
    format_information_block,
    handle_retrieve_request,
    pack_interleaved_rollouts,
    parse_llm_action,
    postprocess_prediction,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_CORPUS = REPO_ROOT / "data" / "sample_corpus.jsonl"


@pytest.fixture(scope="module")
def sample_index() -> BM25Index:
    return BM25Index.from_jsonl(SAMPLE_CORPUS, cache_size=128)


def test_bm25_multihop_and_distractor_ranking(sample_index: BM25Index) -> None:
    """BM25 must separate Christopher Nolan (UCL) from distractor Jonathan Nolan (Georgetown)."""
    hop1 = sample_index.search("Inception directed by Christopher Nolan", topk=3)
    assert len(hop1) >= 2
    assert hop1[0].document.title in {"Inception", "Christopher Nolan"}

    hop2 = sample_index.search("Christopher Nolan studied English literature university", topk=2)
    assert hop2[0].document.title == "Christopher Nolan"
    assert "University College London" in hop2[0].document.text

    hop3 = sample_index.search("University College London founded year 1826", topk=2)
    assert hop3[0].document.title == "University College London"
    assert "1826" in hop3[0].document.text


def test_bm25_hyphenated_identifiers(sample_index: BM25Index) -> None:
    """Hyphenated LLM/RL identifiers like Search-R1 and Sentinel-1 must rank exact match #1."""
    r1_hits = sample_index.search("Search-R1 Retrieved Token Masking", topk=2)
    assert r1_hits[0].document.title == "Search-R1"

    sar_hits = sample_index.search("Sentinel-1 C-band SAR HH HV", topk=2)
    assert sar_hits[0].document.title == "Sentinel-1"
    assert sar_hits[0].score > sar_hits[1].score


def test_lru_cache_hits_for_grpo_group_queries() -> None:
    """Repeated queries within a GRPO rollout group (G=6) must hit the LRU cache."""
    fresh_index = BM25Index.from_jsonl(SAMPLE_CORPUS, cache_size=16)
    group_queries = ["Parasite director Bong Joon-ho"] * 6
    results = fresh_index.batch_search(group_queries, topk=2)
    assert all(r[0].document.title in {"Parasite (2019 film)", "Bong Joon-ho"} for r in results)

    stats = fresh_index.get_stats()
    assert stats["total_queries"] == 6
    assert stats["cache_misses"] == 1
    assert stats["cache_hits"] == 5
    assert stats["cache_hit_rate"] == pytest.approx(5 / 6, abs=1e-3)


def test_retrieve_handler_wire_schema(sample_index: BM25Index) -> None:
    """Verify Search-R1 `/retrieve` JSON contract for both `return_scores=True` and `False`."""
    scored = handle_retrieve_request(
        sample_index,
        {"queries": ["Kip Thorne Nobel Prize LIGO"], "topk": 2, "return_scores": True},
    )["result"]
    assert len(scored) == 1
    assert len(scored[0]) == 2
    top_entry = scored[0][0]
    assert "document" in top_entry and "score" in top_entry
    assert top_entry["document"]["title"] == "Kip Thorne"
    assert top_entry["document"]["contents"].startswith('"Kip Thorne"\n')

    unscored = handle_retrieve_request(
        sample_index,
        {"queries": ["Bong Joon-ho Yonsei University"], "topk": 1, "return_scores": False},
    )["result"]
    assert len(unscored) == 1
    assert unscored[0][0]["title"] == "Bong Joon-ho"
    assert "score" not in unscored[0][0]

    with pytest.raises(ValueError, match="list of strings"):
        handle_retrieve_request(sample_index, {"queries": "not-a-list"})


def test_http_server_wire_compatibility() -> None:
    """Verify live TCP HTTP server + HTTPRetrieverClient wire round-trip."""
    idx = BM25Index.from_jsonl(SAMPLE_CORPUS, cache_size=64)
    server = create_stdlib_http_server(idx, host="127.0.0.1", port=0, default_topk=3, quiet=True)
    host, port = server.server_address
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        client = HTTPRetrieverClient(base_url=f"http://{host}:{port}", default_topk=3)
        try:
            health = client.health()
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, PermissionError):
                pytest.skip("Loopback TCP connect restricted by OS sandbox.")
            raise
        assert health["status"] == "ok"
        assert health["num_docs"] == 24

        scored = client.batch_search(["Kip Thorne Nobel Prize LIGO"], topk=2, return_scores=True)
        assert scored[0][0]["document"]["title"] == "Kip Thorne"

        local_client = LocalRetrieverClient(idx, default_topk=3)
        assert local_client.batch_search(["veRL HybridFlow"], topk=2, return_scores=True) == (
            client.batch_search(["veRL HybridFlow"], topk=2, return_scores=True)
        )

        no_proxy_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        bad_req = urllib.request.Request(
            f"http://{host}:{port}/retrieve",
            data=json.dumps({"queries": "not-a-list"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            no_proxy_opener.open(bad_req, timeout=5.0)
        assert exc_info.value.code == 422
    finally:
        server.shutdown()
        server.server_close()


def test_postprocess_and_action_parser_edge_cases() -> None:
    """Verify stop-tag truncation and anti-reward-hacking format gates."""
    # Case 1: Model continues generating fake <information> after </search> -> truncated cleanly
    raw_overgen = (
        "<think> Need to look up Yonsei University. </think>\n"
        "<search> Yonsei University location </search>\n"
        "<information> Fake passage </information>\n<answer> Seoul </answer>"
    )
    truncated = postprocess_prediction(raw_overgen)
    assert truncated.endswith("</search>")
    parsed = parse_llm_action(raw_overgen)
    assert parsed.action_type == "search"
    assert parsed.content == "Yonsei University location"
    assert parsed.has_strict_format is True

    # Case 2: Model fabricates <information> BEFORE </answer> in a single turn -> strict format False
    cheating_turn = (
        "<think> Let me pretend I searched. </think>\n"
        "<information> Fabricated evidence </information>\n"
        "<answer> Paris </answer>"
    )
    parsed_cheat = parse_llm_action(cheating_turn)
    assert parsed_cheat.action_type == "answer"
    assert parsed_cheat.has_strict_format is False

    # Case 3: Missing <think> block -> action still parsed for eval, but strict format False
    no_think = "<answer> 1826 </answer>"
    parsed_no_think = parse_llm_action(no_think)
    assert parsed_no_think.action_type == "answer"
    assert parsed_no_think.content == "1826"
    assert parsed_no_think.has_strict_format is False

    # Case 4: Empty query or unclosed tags -> invalid
    assert parse_llm_action("<think> hmm </think> <search>   </search>").action_type == "invalid"
    assert parse_llm_action("<think> rambling without closing tag").action_type == "invalid"


def test_format_information_block_layout(sample_index: BM25Index) -> None:
    local_client = LocalRetrieverClient(sample_index)
    docs = local_client.batch_search(["European Space Agency headquarters"], topk=1)[0]
    info_block = format_information_block(docs)
    assert info_block.startswith("\n\n<information>Doc 1(Title: European Space Agency)")
    assert "Paris, France" in info_block
    assert info_block.endswith("</information>\n\n")
    assert format_information_block([]) == "\n\n<information>No relevant documents found.</information>\n\n"


def test_pack_interleaved_rollouts_and_retrieved_token_masking() -> None:
    """Verify exact tensor shapes, left prompt padding, right response padding, and info_loss_mask."""
    # Batch size B = 2:
    # Sample 0: prompt len 3, model(4) + info(5) + model(2) -> resp len 11
    # Sample 1: prompt len 5, model(3) -> resp len 3
    prompts = [[101, 102, 103], [201, 202, 203, 204, 205]]
    trajectories = [
        [
            TrajectorySegment([11, 12, 13, 14], is_model_generated=True),
            TrajectorySegment([901, 902, 903, 904, 905], is_model_generated=False),
            TrajectorySegment([15, 16], is_model_generated=True),
        ],
        [
            TrajectorySegment([21, 22, 23], is_model_generated=True),
        ],
    ]

    batch = pack_interleaved_rollouts(prompts, trajectories, pad_token_id=0)

    # P = 5, R = 11 -> P + R = 16
    assert batch.input_ids.shape == (2, 16)
    assert batch.attention_mask.shape == (2, 16)
    assert batch.response_ids.shape == (2, 11)
    assert batch.response_mask.shape == (2, 11)
    assert batch.info_loss_mask.shape == (2, 11)

    # Sample 0 prompt must be left-padded with two 0s at indices [0, 1]
    np.testing.assert_array_equal(batch.input_ids[0, :5], [0, 0, 101, 102, 103])
    np.testing.assert_array_equal(batch.attention_mask[0, :5], [0, 0, 1, 1, 1])

    # Sample 0 response_mask is all 1s (length 11), while info_loss_mask zeroes out indices [4..8]
    np.testing.assert_array_equal(batch.response_mask[0], [1] * 11)
    np.testing.assert_array_equal(batch.info_loss_mask[0], [1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1])

    # Sample 1 response is right-padded from index 3..10; both masks must be 0 on padding
    np.testing.assert_array_equal(batch.response_ids[1], [21, 22, 23, 0, 0, 0, 0, 0, 0, 0, 0])
    np.testing.assert_array_equal(batch.response_mask[1], [1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    np.testing.assert_array_equal(batch.info_loss_mask[1], [1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
