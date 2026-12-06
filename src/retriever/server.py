"""Search-R1 wire-compatible HTTP retrieval server and client adapters.

Wire contract (`POST /retrieve`), 100% compatible with `PeterGriffinJin/Search-R1`:
Request JSON:
    {
        "queries": ["Christopher Nolan alma mater", "UCL location"],
        "topk": 3,
        "return_scores": true
    }

Response JSON (`return_scores=true`):
    {
        "result": [
            [
                {
                    "document": {
                        "id": "wiki_002",
                        "title": "Christopher Nolan",
                        "text": "...",
                        "contents": "\"Christopher Nolan\"\\n..."
                    },
                    "score": 5.4123
                }
            ],
            [...]
        ]
    }

Supports two server backends:
- `stdlib` (`ThreadingHTTPServer`): zero third-party server dependencies, instant startup
  for local development, automated CI tests, and restricted cluster environments.
- `fastapi` (`FastAPI` + `uvicorn`): optional high-concurrency ASGI mode when installed.
"""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any, Dict, List, Optional, Sequence
import urllib.error
import urllib.request

from .bm25_engine import BM25Index, SearchHit


def format_retrieve_payload(
    batch_hits: Sequence[Sequence[SearchHit]],
    return_scores: bool = False,
) -> Dict[str, List[List[Dict[str, Any]]]]:
    """Serialize `BM25Index.batch_search` output into Search-R1 `/retrieve` JSON schema."""
    result: List[List[Dict[str, Any]]] = []
    for hits in batch_hits:
        query_items: List[Dict[str, Any]] = []
        for hit in hits:
            doc_dict = hit.document.to_search_r1_dict()
            if return_scores:
                query_items.append({"document": doc_dict, "score": round(hit.score, 6)})
            else:
                query_items.append(doc_dict)
        result.append(query_items)
    return {"result": result}


def handle_retrieve_request(
    index: BM25Index,
    payload: Dict[str, Any],
    default_topk: int = 3,
) -> Dict[str, Any]:
    """Validate incoming JSON request dict and execute batch BM25 search."""
    if not isinstance(payload, dict):
        raise ValueError("Request body must be a JSON object.")

    queries = payload.get("queries")
    if queries is None and "query" in payload:
        queries = [payload["query"]]

    if not isinstance(queries, list) or not all(isinstance(q, str) for q in queries):
        raise ValueError("Field 'queries' must be a list of strings.")

    topk = payload.get("topk", default_topk)
    if not isinstance(topk, int) or topk < 1:
        raise ValueError(f"Field 'topk' must be a positive integer, got {topk!r}.")

    return_scores = bool(payload.get("return_scores", False))
    batch_hits = index.batch_search(queries, topk=topk)
    return format_retrieve_payload(batch_hits, return_scores=return_scores)


class _RetrieverHTTPRequestHandler(BaseHTTPRequestHandler):
    """Thread-safe HTTP handler implementing `/retrieve`, `/health`, and `/stats`."""

    index: BM25Index
    default_topk: int = 3
    quiet: bool = True

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        if not self.quiet:
            super().log_message(format, *args)

    def _send_json(self, status: int, data: Dict[str, Any]) -> None:
        raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health":
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "num_docs": self.index.num_docs,
                    "vocab_size": self.index.vocab_size,
                },
            )
        elif self.path == "/stats":
            self._send_json(HTTPStatus.OK, self.index.get_stats())
        else:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {self.path}"})

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/retrieve":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {self.path}"})
            return

        content_len = int(self.headers.get("Content-Length", "0"))
        body_bytes = self.rfile.read(content_len) if content_len > 0 else b"{}"
        try:
            payload = json.loads(body_bytes.decode("utf-8"))
            response_data = handle_retrieve_request(
                self.index,
                payload=payload,
                default_topk=self.default_topk,
            )
            self._send_json(HTTPStatus.OK, response_data)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON: {exc}"})
        except ValueError as exc:
            self._send_json(HTTPStatus.UNPROCESSABLE_ENTITY, {"error": str(exc)})
        except Exception as exc:  # pragma: no cover - defensive guard
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})


def create_stdlib_http_server(
    index: BM25Index,
    host: str = "127.0.0.1",
    port: int = 8000,
    default_topk: int = 3,
    quiet: bool = True,
) -> ThreadingHTTPServer:
    """Create a multi-threaded HTTP server exposing the Search-R1 `/retrieve` contract."""

    class BoundHandler(_RetrieverHTTPRequestHandler):
        pass

    BoundHandler.index = index
    BoundHandler.default_topk = default_topk
    BoundHandler.quiet = quiet
    return ThreadingHTTPServer((host, port), BoundHandler)


def create_fastapi_app(index: BM25Index, default_topk: int = 3) -> Any:
    """Create an optional FastAPI ASGI application if `fastapi` is installed."""
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel, Field

    app = FastAPI(title="Agentic-Search-R1 Retrieval Server", version="0.1.0")

    class RetrieveRequest(BaseModel):
        queries: Optional[List[str]] = None
        query: Optional[str] = None
        topk: int = Field(default=default_topk, ge=1)
        return_scores: bool = False

    @app.get("/health")
    def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "num_docs": index.num_docs,
            "vocab_size": index.vocab_size,
        }

    @app.get("/stats")
    def stats() -> Dict[str, Any]:
        return index.get_stats()

    @app.post("/retrieve")
    def retrieve(req: RetrieveRequest) -> Dict[str, Any]:
        try:
            return handle_retrieve_request(
                index,
                payload=req.model_dump() if hasattr(req, "model_dump") else req.dict(),
                default_topk=default_topk,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    return app


class LocalRetrieverClient:
    """In-process retriever client sharing the exact same interface as `HTTPRetrieverClient`."""

    def __init__(self, index: BM25Index, default_topk: int = 3) -> None:
        self.index = index
        self.default_topk = default_topk

    def health(self) -> Dict[str, Any]:
        return {
            "status": "ok",
            "num_docs": self.index.num_docs,
            "vocab_size": self.index.vocab_size,
        }

    def stats(self) -> Dict[str, Any]:
        return self.index.get_stats()

    def search(
        self,
        query: str,
        topk: Optional[int] = None,
        return_scores: bool = True,
    ) -> List[Dict[str, Any]]:
        return self.batch_search([query], topk=topk, return_scores=return_scores)[0]

    def batch_search(
        self,
        queries: Sequence[str],
        topk: Optional[int] = None,
        return_scores: bool = True,
    ) -> List[List[Dict[str, Any]]]:
        k = self.default_topk if topk is None else topk
        resp = handle_retrieve_request(
            self.index,
            {"queries": list(queries), "topk": k, "return_scores": return_scores},
            default_topk=self.default_topk,
        )
        return resp["result"]


class HTTPRetrieverClient:
    """HTTP client used by rollout workers to query the local/cluster `/retrieve` service."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000",
        default_topk: int = 3,
        timeout_sec: float = 10.0,
        trust_env_proxy: bool = False,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.default_topk = default_topk
        self.timeout_sec = timeout_sec
        # Bypass OS/system HTTP proxies by default so localhost / intra-cluster RPCs
        # are never hijacked by Clash/v2ray or corporate proxy env vars.
        self._opener = (
            urllib.request.build_opener()
            if trust_env_proxy
            else urllib.request.build_opener(urllib.request.ProxyHandler({}))
        )

    def health(self) -> Dict[str, Any]:
        req = urllib.request.Request(f"{self.base_url}/health", method="GET")
        with self._opener.open(req, timeout=self.timeout_sec) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def stats(self) -> Dict[str, Any]:
        req = urllib.request.Request(f"{self.base_url}/stats", method="GET")
        with self._opener.open(req, timeout=self.timeout_sec) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def search(
        self,
        query: str,
        topk: Optional[int] = None,
        return_scores: bool = True,
    ) -> List[Dict[str, Any]]:
        return self.batch_search([query], topk=topk, return_scores=return_scores)[0]

    def batch_search(
        self,
        queries: Sequence[str],
        topk: Optional[int] = None,
        return_scores: bool = True,
    ) -> List[List[Dict[str, Any]]]:
        k = self.default_topk if topk is None else topk
        payload_bytes = json.dumps(
            {
                "queries": list(queries),
                "topk": int(k),
                "return_scores": bool(return_scores),
            },
            ensure_ascii=False,
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/retrieve",
            data=payload_bytes,
            headers={"Content-Type": "application/json; charset=utf-8"},
            method="POST",
        )
        try:
            with self._opener.open(req, timeout=self.timeout_sec) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return data["result"]
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"Retriever HTTP {exc.code} from {self.base_url}/retrieve: {detail}"
            ) from exc
