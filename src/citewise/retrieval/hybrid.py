"""Hybrid retrieval combining vector search and BM25 with RRF, MMR, and parent-child expansion."""

from __future__ import annotations

import concurrent.futures
import hashlib
import logging
import math
import re
from collections import Counter

from langchain_core.documents import Document

from citewise.config import Settings, get_settings
from citewise.retrieval.bm25 import BM25Index
from citewise.retrieval.vector_store import ChromaStore

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def chunk_key(doc: Document) -> str:
    """Return a deterministic identifier for deduplicating a chunk across stores."""
    doc_id = doc.metadata.get("doc_id")
    chunk_index = doc.metadata.get("chunk_index")
    if doc_id is not None and chunk_index is not None and str(doc_id) and str(chunk_index) != "":
        return f"{doc_id}_{chunk_index}"

    file_name = str(doc.metadata.get("file_name", ""))
    content_hash = str(doc.metadata.get("content_hash", ""))
    if content_hash:
        return f"{file_name}:{content_hash}"

    page = str(doc.metadata.get("page", ""))
    digest = hashlib.sha256(doc.page_content.encode("utf-8")).hexdigest()[:16]
    return f"{file_name}:{page}:{digest}"


def reciprocal_rank_fusion(
    ranked_lists: list[list[tuple[Document, float]]],
    k: int = 60,
    weights: list[float] | None = None,
) -> list[tuple[Document, float]]:
    """Merge multiple ranked retrieval lists using Reciprocal Rank Fusion (RRF).

    Score formula per list *i* and 1-based rank *r*: ``weight_i / (k + r)``.
    """
    if not ranked_lists:
        return []

    list_weights = weights if weights is not None else [1.0] * len(ranked_lists)
    if len(list_weights) != len(ranked_lists):
        raise ValueError("weights length must match ranked_lists length")

    scores: dict[str, float] = {}
    docs_by_key: dict[str, Document] = {}
    best_rank: dict[str, int] = {}

    for list_idx, ranked in enumerate(ranked_lists):
        weight = list_weights[list_idx]
        seen_in_list: set[str] = set()
        for rank, (doc, _raw_score) in enumerate(ranked, start=1):
            key = chunk_key(doc)
            if key in seen_in_list:
                continue
            seen_in_list.add(key)

            scores[key] = scores.get(key, 0.0) + (weight / (k + rank))
            if key not in docs_by_key:
                docs_by_key[key] = doc
                best_rank[key] = rank
            else:
                best_rank[key] = min(best_rank[key], rank)

    ordered_keys = sorted(
        scores.keys(),
        key=lambda key: (-scores[key], best_rank[key]),
    )
    return [(docs_by_key[key], scores[key]) for key in ordered_keys]


def _term_freq_vector(text: str) -> Counter[str]:
    """Build unigram + bigram term frequency counter for similarity checks."""
    tokens = _TOKEN_RE.findall(text.lower())
    if not tokens:
        return Counter()
    counts: Counter[str] = Counter(tokens)
    for i in range(len(tokens) - 1):
        counts[f"{tokens[i]}_{tokens[i + 1]}"] += 1
    return counts


def _text_similarity(text_a: str, text_b: str) -> float:
    """Cosine similarity in ``[0.0, 1.0]`` between two chunk texts."""
    vec_a = _term_freq_vector(text_a)
    vec_b = _term_freq_vector(text_b)
    if not vec_a or not vec_b:
        return 0.0

    # Iterate over the smaller counter for speed
    if len(vec_a) > len(vec_b):
        vec_a, vec_b = vec_b, vec_a

    dot = sum(val * vec_b[tok] for tok, val in vec_a.items() if tok in vec_b)
    if dot == 0:
        return 0.0

    norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
    norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return min(1.0, dot / (norm_a * norm_b))


def mmr_filter(
    docs_with_scores: list[tuple[Document, float]],
    k: int,
    lambda_mult: float = 0.7,
    similarity_threshold: float = 0.85,
) -> list[tuple[Document, float]]:
    """Select up to *k* diverse chunks using Maximal Marginal Relevance (MMR).

    Balances relevance against redundancy with already-selected chunks, and
    drops near-duplicate chunks whose cosine similarity exceeds
    *similarity_threshold*.
    """
    if not docs_with_scores or k <= 0:
        return []

    sorted_candidates = sorted(docs_with_scores, key=lambda item: item[1], reverse=True)
    raw_scores = [score for _doc, score in sorted_candidates]
    min_s = min(raw_scores)
    max_s = max(raw_scores)
    span = max_s - min_s

    norm_scores = [(score - min_s) / span if span > 0.0 else 1.0 for score in raw_scores]

    selected_indices: list[int] = [0]
    remaining = list(range(1, len(sorted_candidates)))

    while remaining and len(selected_indices) < k:
        best_idx: int | None = None
        best_mmr = float("-inf")
        next_remaining: list[int] = []

        for idx in remaining:
            cand_text = sorted_candidates[idx][0].page_content
            max_sim = max(
                _text_similarity(cand_text, sorted_candidates[sel_i][0].page_content)
                for sel_i in selected_indices
            )
            if similarity_threshold < 1.0 and max_sim >= similarity_threshold:
                # Near-duplicate of an already selected chunk: filter out
                continue

            next_remaining.append(idx)
            mmr_score = lambda_mult * norm_scores[idx] - (1.0 - lambda_mult) * max_sim
            if mmr_score > best_mmr:
                best_mmr = mmr_score
                best_idx = idx

        if best_idx is None:
            break

        selected_indices.append(best_idx)
        remaining = [i for i in next_remaining if i != best_idx]

    return [sorted_candidates[i] for i in selected_indices]


def expand_parent_chunks(
    docs_with_scores: list[tuple[Document, float]],
    chroma_store: ChromaStore | None = None,
    bm25_index: BM25Index | None = None,
    parent_map: dict[str, Document] | None = None,
) -> list[tuple[Document, float]]:
    """Replace matched child chunks with their full parent section Documents.

    Deduplicates by ``parent_id`` while preserving rank order and highest
    score per parent section.
    """
    if not docs_with_scores:
        return []

    resolved_parents: dict[str, Document] = dict(parent_map) if parent_map else {}

    # Seed with any parent chunks already present in the input list
    for doc, _score in docs_with_scores:
        pid = str(doc.metadata.get("parent_id", ""))
        if pid and str(doc.metadata.get("is_parent", "")) == "true":
            resolved_parents.setdefault(pid, doc)

    missing_pids = [
        str(doc.metadata.get("parent_id", ""))
        for doc, _score in docs_with_scores
        if str(doc.metadata.get("parent_id", ""))
        and str(doc.metadata.get("is_parent", "")) == "false"
        and str(doc.metadata.get("parent_id", "")) not in resolved_parents
    ]
    missing_unique = list(dict.fromkeys(missing_pids))

    if missing_unique and bm25_index is not None:
        resolved_parents.update(bm25_index.get_parents_by_ids(missing_unique))
        missing_unique = [pid for pid in missing_unique if pid not in resolved_parents]

    if missing_unique and chroma_store is not None:
        resolved_parents.update(chroma_store.get_parents_by_ids(missing_unique))

    expanded: list[tuple[Document, float]] = []
    seen_parents: set[str] = set()
    seen_keys: set[str] = set()

    for doc, score in docs_with_scores:
        pid = str(doc.metadata.get("parent_id", ""))
        if pid:
            if pid in seen_parents:
                continue
            seen_parents.add(pid)
            if pid in resolved_parents and str(doc.metadata.get("is_parent", "")) == "false":
                expanded.append((resolved_parents[pid], score))
            else:
                expanded.append((doc, score))
        else:
            key = chunk_key(doc)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            expanded.append((doc, score))

    return expanded


class HybridRetriever:
    """Runs vector search and BM25 in parallel and merges with RRF."""

    def __init__(
        self,
        chroma_store: ChromaStore,
        bm25_index: BM25Index | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._chroma = chroma_store
        self._bm25 = bm25_index
        self._settings = settings or get_settings()

    def search(
        self,
        query: str,
        k: int | None = None,
        *,
        use_hybrid: bool | None = None,
        doc_ids: list[str] | None = None,
    ) -> list[tuple[Document, float]]:
        """Retrieve top *k* candidate chunks (hybrid RRF or vector-only)."""
        clean_query = query.strip()
        if not clean_query:
            return []

        top_k = k if k is not None else self._settings.top_k_candidates
        hybrid_enabled = self._settings.use_hybrid if use_hybrid is None else use_hybrid
        where_filter: dict[str, object] | None = None
        if doc_ids:
            where_filter = (
                {"doc_id": doc_ids[0]} if len(doc_ids) == 1 else {"doc_id": {"$in": doc_ids}}
            )

        if not hybrid_enabled or self._bm25 is None or self._bm25.count() == 0:
            if where_filter is not None:
                return self._chroma.similarity_search(clean_query, k=top_k, where=where_filter)
            return self._chroma.similarity_search(clean_query, k=top_k)

        bm25_index = self._bm25
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            if where_filter is not None:
                vec_future = executor.submit(
                    self._chroma.similarity_search, clean_query, top_k, where_filter
                )
            else:
                vec_future = executor.submit(self._chroma.similarity_search, clean_query, top_k)
            if doc_ids is not None:
                bm25_future = executor.submit(bm25_index.search, clean_query, top_k, doc_ids)
            else:
                bm25_future = executor.submit(bm25_index.search, clean_query, top_k)
            vec_results = vec_future.result()
            bm25_results = bm25_future.result()

        fused = reciprocal_rank_fusion(
            [vec_results, bm25_results],
            k=self._settings.rrf_k,
        )
        logger.debug(
            "Hybrid search: vec=%d, bm25=%d -> fused=%d (returning %d)",
            len(vec_results),
            len(bm25_results),
            len(fused),
            min(top_k, len(fused)),
        )
        return fused[:top_k]
