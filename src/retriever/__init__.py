"""Public exports for `src.retriever`."""

from .bm25_engine import BM25Index, CorpusDocument, SearchHit, tokenize
from .protocol import (
    SEARCH_R1_SYSTEM_PROMPT,
    PackedRolloutBatch,
    ParsedAction,
    TrajectorySegment,
    build_search_r1_prompt,
    format_information_block,
    pack_interleaved_rollouts,
    parse_llm_action,
    passages_to_string,
    postprocess_prediction,
)
from .server import (
    HTTPRetrieverClient,
    LocalRetrieverClient,
    create_fastapi_app,
    create_stdlib_http_server,
    format_retrieve_payload,
    handle_retrieve_request,
)

__all__ = [
    "BM25Index",
    "CorpusDocument",
    "SearchHit",
    "tokenize",
    "SEARCH_R1_SYSTEM_PROMPT",
    "ParsedAction",
    "TrajectorySegment",
    "PackedRolloutBatch",
    "build_search_r1_prompt",
    "postprocess_prediction",
    "parse_llm_action",
    "passages_to_string",
    "format_information_block",
    "pack_interleaved_rollouts",
    "HTTPRetrieverClient",
    "LocalRetrieverClient",
    "create_stdlib_http_server",
    "create_fastapi_app",
    "format_retrieve_payload",
    "handle_retrieve_request",
]
