"""Vectorized Okapi BM25 retrieval engine with thread-safe LRU query cache.

Designed for Search-R1 / veRL multi-turn Agentic RL rollouts:
1. Zero Java/Pyserini dependency: pure Python + NumPy inverted index, portable across
   Windows debugging hosts, shared university Linux GPU clusters (no root), and AutoDL.
2. Exact Search-R1 corpus compatibility: parses `{"id": ..., "contents": "\"Title\"\\nText"}`
   as well as `{"id": ..., "title": ..., "text": ...}` JSONL files.
3. Group-Rollout Query Caching: in GRPO, each prompt spawns G rollouts (e.g. G=5~8) that
   frequently emit identical first-hop `<search>` queries. Thread-safe LRU caching eliminates
   redundant lexical scoring and stabilizes rollout latency.
"""

from __future__ import annotations

from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import threading
import time
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

# Matches ASCII alphanumeric words (including hyphenated model names like qwen3-4b / search-r1)
# OR individual CJK ideographs so mixed English/Chinese queries work out of the box.
_TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*|[\u4e00-\u9fff]")

_DEFAULT_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "in",
        "into",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "to",
        "was",
        "were",
        "with",
    }
)


@dataclass(frozen=True)
class CorpusDocument:
    """Single passage entry following Search-R1's `contents` convention."""

    doc_id: str
    title: str
    text: str
    contents: str

    @classmethod
    def from_dict(cls, raw: Dict[str, object], fallback_id: int = 0) -> "CorpusDocument":
        doc_id = str(raw.get("id", f"doc_{fallback_id}"))
        if "contents" in raw and raw["contents"] is not None:
            contents = str(raw["contents"]).strip()
            title, text = _split_search_r1_contents(contents)
        else:
            title = str(raw.get("title", "")).strip()
            text = str(raw.get("text", "")).strip()
            contents = f'"{title}"\n{text}' if title else text
        return cls(doc_id=doc_id, title=title, text=text, contents=contents)

    def to_search_r1_dict(self) -> Dict[str, str]:
        return {
            "id": self.doc_id,
            "title": self.title,
            "text": self.text,
            "contents": self.contents,
        }


def _split_search_r1_contents(contents: str) -> Tuple[str, str]:
    """Split Search-R1 `\"Title\"\\nBody...` format into `(title, body)`."""
    if "\n" in contents:
        first_line, rest = contents.split("\n", 1)
        cleaned_title = first_line.strip()
        if len(cleaned_title) >= 2 and cleaned_title[0] == '"' and cleaned_title[-1] == '"':
            cleaned_title = cleaned_title[1:-1]
        return cleaned_title, rest.strip()
    return "", contents.strip()


def tokenize(text: str, remove_stopwords: bool = True) -> List[str]:
    """Tokenize English/CJK text into normalized lexical terms.

    Hyphenated compounds like `search-r1` emit both the full token `search-r1`
    and sub-parts `['search', 'r1']` to preserve exact identifier precision
    while maintaining partial-match recall.
    """
    lowered = text.lower()
    raw_tokens = _TOKEN_PATTERN.findall(lowered)
    tokens: List[str] = []
    for tok in raw_tokens:
        if "-" in tok:
            tokens.append(tok)
            for part in tok.split("-"):
                if part and (not remove_stopwords or part not in _DEFAULT_STOPWORDS):
                    tokens.append(part)
        else:
            if not remove_stopwords or tok not in _DEFAULT_STOPWORDS:
                tokens.append(tok)
    return tokens


@dataclass
class SearchHit:
    """Ranked retrieval hit with BM25 relevance score."""

    document: CorpusDocument
    score: float


class BM25Index:
    """Vectorized inverted-index Okapi BM25 retriever with thread-safe LRU cache.

    Mathematical formulation (Robertson / Lucene smoothed IDF):
        IDF(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))
        score(q, d) = sum_{t in q} qtf(t) * IDF(t) * (tf(t, d) * (k1 + 1))
                      / (tf(t, d) + k1 * (1 - b + b * |d| / avgdl))
    """

    def __init__(
        self,
        documents: Sequence[CorpusDocument],
        k1: float = 1.5,
        b: float = 0.75,
        cache_size: int = 4096,
        remove_stopwords: bool = True,
    ) -> None:
        if not documents:
            raise ValueError("BM25Index requires at least one CorpusDocument.")
        if k1 < 0:
            raise ValueError(f"k1 must be non-negative, got {k1}")
        if not (0.0 <= b <= 1.0):
            raise ValueError(f"b must be in [0, 1], got {b}")

        self.documents: List[CorpusDocument] = list(documents)
        self.num_docs: int = len(self.documents)
        self.k1: float = float(k1)
        self.b: float = float(b)
        self.remove_stopwords: bool = remove_stopwords

        # Build inverted index: term -> (doc_indices: int32[df], term_freqs: float32[df])
        doc_lengths = np.zeros(self.num_docs, dtype=np.float32)
        postings_docs: Dict[str, List[int]] = defaultdict(list)
        postings_tfs: Dict[str, List[float]] = defaultdict(list)

        for idx, doc in enumerate(self.documents):
            # Index both title and body; title terms naturally appear in `contents`.
            terms = tokenize(doc.contents, remove_stopwords=self.remove_stopwords)
            doc_lengths[idx] = float(len(terms))
            if not terms:
                continue
            counts = Counter(terms)
            for term, tf in counts.items():
                postings_docs[term].append(idx)
                postings_tfs[term].append(float(tf))

        self.doc_lengths: np.ndarray = doc_lengths
        avgdl = float(doc_lengths.mean()) if self.num_docs > 0 else 1.0
        self.avgdl: float = max(avgdl, 1e-6)

        # Precompute per-document length normalization denominator term: k1 * (1 - b + b * |d| / avgdl)
        self._doc_norm: np.ndarray = (
            self.k1 * (1.0 - self.b + self.b * (self.doc_lengths / self.avgdl))
        ).astype(np.float32)

        self.idf: Dict[str, float] = {}
        self._postings: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        for term, doc_idx_list in postings_docs.items():
            df = len(doc_idx_list)
            idf_val = math.log(1.0 + (self.num_docs - df + 0.5) / (df + 0.5))
            self.idf[term] = idf_val
            self._postings[term] = (
                np.asarray(doc_idx_list, dtype=np.int32),
                np.asarray(postings_tfs[term], dtype=np.float32),
            )

        # Thread-safe LRU cache & runtime telemetry
        self.cache_size: int = max(0, int(cache_size))
        self._cache: "OrderedDict[Tuple[str, int], List[SearchHit]]" = OrderedDict()
        self._lock = threading.Lock()
        self._cache_hits: int = 0
        self._cache_misses: int = 0
        self._total_queries: int = 0
        self._total_latency_sec: float = 0.0

    @property
    def vocab_size(self) -> int:
        return len(self.idf)

    @classmethod
    def from_jsonl(
        cls,
        corpus_path: str | Path,
        k1: float = 1.5,
        b: float = 0.75,
        cache_size: int = 4096,
        max_docs: Optional[int] = None,
    ) -> "BM25Index":
        """Load Search-R1 JSONL corpus (`id`, `contents` or `title`/`text`) and build index."""
        path = Path(corpus_path)
        if not path.exists():
            raise FileNotFoundError(f"Corpus JSONL file not found: {path}")

        docs: List[CorpusDocument] = []
        with path.open("r", encoding="utf-8") as f:
            for line_idx, line in enumerate(f):
                stripped = line.strip()
                if not stripped:
                    continue
                raw = json.loads(stripped)
                docs.append(CorpusDocument.from_dict(raw, fallback_id=line_idx))
                if max_docs is not None and len(docs) >= max_docs:
                    break
        return cls(docs, k1=k1, b=b, cache_size=cache_size)

    def _score_uncached(self, normalized_query: str, topk: int) -> List[SearchHit]:
        query_terms = tokenize(normalized_query, remove_stopwords=self.remove_stopwords)
        if not query_terms and self.remove_stopwords:
            # Fallback if query consisted solely of stopwords (e.g. "to be or not to be")
            query_terms = tokenize(normalized_query, remove_stopwords=False)

        if not query_terms:
            return []

        scores = np.zeros(self.num_docs, dtype=np.float32)
        q_counts = Counter(query_terms)
        k1_plus_1 = self.k1 + 1.0

        for term, qtf in q_counts.items():
            posting = self._postings.get(term)
            if posting is None:
                continue
            doc_indices, tfs = posting
            idf_val = self.idf[term]
            denom = tfs + self._doc_norm[doc_indices]
            contrib = (float(qtf) * idf_val) * ((tfs * k1_plus_1) / denom)
            scores[doc_indices] += contrib

        k = min(max(1, int(topk)), self.num_docs)
        # Filter strictly positive scores first; if fewer than k match, pad only if needed?
        # Standard Search-R1 BM25/Pyserini returns top-k positive hits (or top-k overall if tied).
        # Returning strictly positive-score hits first, then deterministic tie-break by doc index:
        positive_indices = np.flatnonzero(scores > 0.0)
        if positive_indices.size == 0:
            return []

        if positive_indices.size <= k:
            ranked_local = positive_indices[np.argsort(-scores[positive_indices], kind="mergesort")]
        else:
            pos_scores = scores[positive_indices]
            part = np.argpartition(-pos_scores, k - 1)[:k]
            sub_indices = positive_indices[part]
            ranked_local = sub_indices[np.argsort(-scores[sub_indices], kind="mergesort")]

        return [
            SearchHit(document=self.documents[int(doc_i)], score=float(scores[int(doc_i)]))
            for doc_i in ranked_local
        ]

    def search(self, query: str, topk: int = 3) -> List[SearchHit]:
        """Search single query string with thread-safe LRU cache lookup."""
        t0 = time.perf_counter()
        norm_q = " ".join(query.strip().lower().split())
        k = max(1, int(topk))
        cache_key = (norm_q, k)

        if self.cache_size > 0:
            with self._lock:
                cached = self._cache.get(cache_key)
                if cached is not None:
                    self._cache.move_to_end(cache_key)
                    self._cache_hits += 1
                    self._total_queries += 1
                    self._total_latency_sec += time.perf_counter() - t0
                    return list(cached)

        hits = self._score_uncached(norm_q, k)

        with self._lock:
            self._cache_misses += 1
            self._total_queries += 1
            if self.cache_size > 0:
                self._cache[cache_key] = list(hits)
                self._cache.move_to_end(cache_key)
                while len(self._cache) > self.cache_size:
                    self._cache.popitem(last=False)
            self._total_latency_sec += time.perf_counter() - t0

        return hits

    def batch_search(self, queries: Iterable[str], topk: int = 3) -> List[List[SearchHit]]:
        """Batch search a list of queries (preserving input order)."""
        return [self.search(q, topk=topk) for q in queries]

    def get_stats(self) -> Dict[str, float | int]:
        """Return thread-safe telemetry snapshot (cache hit rate, QPS/latency)."""
        with self._lock:
            total = self._total_queries
            hits = self._cache_hits
            misses = self._cache_misses
            avg_ms = (self._total_latency_sec / total * 1000.0) if total > 0 else 0.0
            hit_rate = (hits / total) if total > 0 else 0.0
            return {
                "num_docs": self.num_docs,
                "vocab_size": self.vocab_size,
                "total_queries": total,
                "cache_hits": hits,
                "cache_misses": misses,
                "cache_hit_rate": round(hit_rate, 4),
                "avg_latency_ms": round(avg_ms, 4),
            }
