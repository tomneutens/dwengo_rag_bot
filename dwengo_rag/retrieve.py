"""Hybrid retrieval: lexical BM25 + dense vectors, fused, reranked, grouped per document."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .chunk import approx_tokens
from .config import Settings
from .index import DenseEncoder, Index, resolve_device, tokenize

LOG = logging.getLogger(__name__)

_RRF_K = 60


@dataclass
class Hit:
    doc: dict[str, Any]
    score: float
    text: str  # what the LLM gets to read: the whole document, or its most relevant part
    section: str = ""
    partial: bool = False


@dataclass
class RetrievalResult:
    hits: list[Hit] = field(default_factory=list)
    confident: bool = False
    languages: list[str] = field(default_factory=list)
    best_score: float = 0.0


class Reranker:
    def __init__(self, settings: Settings) -> None:
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(settings.rerank_model, device=resolve_device(settings.device))
        # Never exceed what the model can take: its position table is the hard limit.
        limits = [settings.rerank_max_length, self.model.tokenizer.model_max_length]
        positions = getattr(self.model.model.config, "max_position_embeddings", None)
        if positions:
            limits.append(positions - 2)
        self.model.max_length = int(min(limits))
        self._max_chars = settings.rerank_max_chars

    def score(self, query: str, passages: list[str]) -> np.ndarray:
        raw = np.asarray(
            self.model.predict([(query, p[: self._max_chars]) for p in passages], show_progress_bar=False),
            dtype=np.float32,
        )
        if raw.size and (raw.min() < 0.0 or raw.max() > 1.0):  # logits: map to 0..1
            raw = 1.0 / (1.0 + np.exp(-raw))
        return raw


class Retriever:
    def __init__(
        self,
        index: Index,
        settings: Settings,
        encoder: DenseEncoder | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        self.index = index
        self.settings = settings
        self.encoder = encoder if index.dense is not None else None
        self.reranker = reranker
        if index.dense is not None and encoder is None:
            LOG.warning("Index has dense vectors but no encoder was given; searching lexically only")

    # ---- candidate generation

    def _candidates(self, query: str, language: str, role: str) -> dict[int, float]:
        """Reciprocal-rank fusion of the lexical and dense rankings within one language."""
        n = self.settings.candidates_per_retriever
        allowed = self.index.chunk_language == language
        if role != "teacher":
            allowed &= ~self.index.chunk_teacher_only
        fused: dict[int, float] = {}

        entry = self.index.bm25.get(language)
        if entry is not None:
            ids, bm25 = entry
            scores = bm25.scores(tokenize(query, language, drop_stopwords=True))
            scores[~allowed[ids]] = 0.0
            for rank, local in enumerate(np.argsort(-scores)[:n]):
                if scores[local] <= 0.0:
                    break
                fused[int(ids[local])] = fused.get(int(ids[local]), 0.0) + 1.0 / (_RRF_K + rank + 1)

        if self.encoder is not None and self.index.dense is not None and allowed.any():
            sims = self.index.dense @ self.encoder.encode_query(query)
            sims[~allowed] = -np.inf
            for rank, idx in enumerate(np.argsort(-sims)[:n]):
                if not np.isfinite(sims[idx]):
                    break
                fused[int(idx)] = fused.get(int(idx), 0.0) + 1.0 / (_RRF_K + rank + 1)
        return fused

    def _rank(self, query: str, language: str, role: str) -> tuple[list[tuple[int, float]], bool]:
        """Ranked (chunk index, score) pairs and whether the top result is trustworthy."""
        fused = self._candidates(query, language, role)
        ranked = sorted(fused.items(), key=lambda kv: -kv[1])[: self.settings.rerank_candidates]
        if not ranked:
            return [], False
        if self.reranker is None:
            # Without a reranker there is no calibrated score; trust any lexical/dense match.
            return ranked, True
        scores = self.reranker.score(query, [self.index.chunks[i]["search_text"] for i, _ in ranked])
        reranked = sorted(zip((i for i, _ in ranked), scores.tolist()), key=lambda kv: -kv[1])
        return reranked, reranked[0][1] >= self.settings.min_rerank_score

    # ---- assembling what the LLM reads

    def _passage(self, chunk_idx: int) -> tuple[str, bool]:
        """Whole document when it fits the per-document budget, else the hit and its neighbours."""
        chunk = self.index.chunks[chunk_idx]
        siblings = self.index.chunks_by_doc[chunk["doc_id"]]
        budget = self.settings.doc_token_budget
        full = self.index.docs[chunk["doc_id"]]["text"]
        if approx_tokens(full) <= budget:
            return full, False
        pos = siblings.index(chunk_idx)
        chosen = [pos]
        used = approx_tokens(chunk["text"])
        for offset in (1, -1, 2, -2):
            j = pos + offset
            if 0 <= j < len(siblings):
                cost = approx_tokens(self.index.chunks[siblings[j]]["text"])
                if used + cost <= budget:
                    chosen.append(j)
                    used += cost
        # Keep only a contiguous run around the hit.
        chosen.sort()
        run = [pos]
        for j in sorted((c for c in chosen if c > pos)):
            if j == run[-1] + 1:
                run.append(j)
        for j in sorted((c for c in chosen if c < pos), reverse=True):
            if j == run[0] - 1:
                run.insert(0, j)
        return "\n\n".join(self.index.chunks[siblings[j]]["text"] for j in run), True

    def search(self, query: str, language: str | None = None, role: str = "student", k: int | None = None) -> RetrievalResult:
        k = k or self.settings.top_k
        language = language if language in self.index.languages else self.settings.default_language
        languages = [language]
        ranked, confident = self._rank(query, language, role)

        # Nothing convincing in the user's language: also look in the default (Dutch) content.
        fallback = self.settings.default_language
        if not confident and language != fallback and fallback in self.index.languages:
            more, more_confident = self._rank(query, fallback, role)
            if more_confident or not ranked:
                ranked = sorted(ranked + more, key=lambda kv: -kv[1])
                confident = more_confident
                languages.append(fallback)

        result = RetrievalResult(confident=confident, languages=languages)
        if not ranked:
            return result
        result.best_score = float(ranked[0][1])

        seen: set[str] = set()
        used_tokens = 0
        for chunk_idx, score in ranked:
            doc_id = self.index.chunks[chunk_idx]["doc_id"]
            if doc_id in seen:
                continue
            text, partial = self._passage(chunk_idx)
            cost = approx_tokens(text)
            if result.hits and used_tokens + cost > self.settings.context_token_budget:
                continue
            seen.add(doc_id)
            used_tokens += cost
            result.hits.append(
                Hit(
                    doc=self.index.docs[doc_id],
                    score=float(score),
                    text=text,
                    section=self.index.chunks[chunk_idx]["section"],
                    partial=partial,
                )
            )
            if len(result.hits) >= k:
                break
        return result
