#!/usr/bin/env python3
"""Launch the Search-R1 compatible local BM25 retrieval HTTP server.

Usage:
    python scripts/serve_retriever.py --corpus data/sample_corpus.jsonl --port 8000 --topk 3
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.retriever import BM25Index, create_fastapi_app, create_stdlib_http_server


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Serve Search-R1 compatible BM25 retriever.")
    parser.add_argument(
        "--corpus",
        type=str,
        default=str(REPO_ROOT / "data" / "sample_corpus.jsonl"),
        help="Path to JSONL passage corpus.",
    )
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Bind host.")
    parser.add_argument("--port", type=int, default=8000, help="Bind port.")
    parser.add_argument("--topk", type=int, default=3, help="Default top-k passages.")
    parser.add_argument("--cache-size", type=int, default=4096, help="LRU query cache capacity.")
    parser.add_argument(
        "--backend",
        choices=["auto", "stdlib", "fastapi"],
        default="auto",
        help="HTTP backend ('auto' uses FastAPI/uvicorn if installed, else ThreadingHTTPServer).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    index = BM25Index.from_jsonl(args.corpus, cache_size=args.cache_size)
    print(
        f"[Retriever] Loaded {index.num_docs} passages "
        f"(vocab={index.vocab_size}, avgdl={index.avgdl:.1f}, cache_size={index.cache_size})"
    )

    use_fastapi = False
    if args.backend in ("auto", "fastapi"):
        try:
            import fastapi  # noqa: F401
            import uvicorn

            use_fastapi = True
        except ImportError:
            if args.backend == "fastapi":
                raise RuntimeError(
                    "Backend 'fastapi' requested, but fastapi/uvicorn are not installed."
                )

    if use_fastapi:
        import uvicorn

        app = create_fastapi_app(index, default_topk=args.topk)
        print(f"[Retriever] Serving FastAPI backend on http://{args.host}:{args.port}/retrieve")
        uvicorn.run(app, host=args.host, port=args.port)
    else:
        server = create_stdlib_http_server(
            index,
            host=args.host,
            port=args.port,
            default_topk=args.topk,
            quiet=False,
        )
        print(
            f"[Retriever] Serving ThreadingHTTPServer backend on "
            f"http://{args.host}:{args.port}/retrieve"
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\n[Retriever] Shutting down.")
        finally:
            server.server_close()


if __name__ == "__main__":
    main()
