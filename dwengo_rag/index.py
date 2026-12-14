"""Build, store and load the search index.

On disk an index is a directory ``<index_dir>/<version>/`` holding ``docs.jsonl``,
``chunks.jsonl``, optionally ``dense.npy``, and ``manifest.json``. ``<index_dir>/current``
is a symlink that is switched atomically once a build is complete, so a running service
never sees a half-written index.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import Stemmer

from . import __version__
from .chunk import chunk_document
from .config import Settings
from .ingest import Document, load_documents

LOG = logging.getLogger(__name__)

_STEMMERS = {"nl": "dutch", "en": "english", "fr": "french", "de": "german"}
_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
_CAMEL_RE = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+")
_stemmer_cache: dict[str, Any] = {}
TITLE_BOOST = 2  # extra copies of the title tokens in the lexical index

STOPWORDS = {
    "nl": set("de het een en van ik je jij we wij is zijn dat die dit deze niet met voor op aan ook maar hoe wat "
              "waarom welke welk kan kun moet mijn naar bij als dan nog wel geen er te om of uit hebben heb "
              "jullie iets daar over zoek wil mij me in zou zelf hun ze zij u uw daarin waarbij".split()),
    "en": set("the a an and of i you we is are that this these not with for on at also but how what why which can "
              "must my to if then there do does have has from about it in be me your some any".split()),
    "fr": set("le la les un une et de du des je tu nous vous est sont que qui ce cette ces ne pas avec pour sur "
              "aussi mais comment quoi pourquoi quel quelle peut dois mon ma dans au aux il elle y en".split()),
    "de": set("der die das ein eine und von ich du wir ist sind dass nicht mit für auf auch aber wie was warum "
              "welche kann muss mein zu wenn dann es gibt im den dem".split()),
}


def tokenize(text: str, language: str, drop_stopwords: bool = False) -> list[str]:
    """Lower-cased, stemmed word tokens. camelCase identifiers also yield their parts,
    so ``digitalWrite`` matches a search for "digital write" as well as the exact name."""
    stop = STOPWORDS.get(language, set()) if drop_stopwords else set()
    stemmer = _stemmer_cache.get(language)
    if stemmer is None:
        stemmer = _stemmer_cache[language] = Stemmer.Stemmer(_STEMMERS.get(language, "dutch"))
    tokens: list[str] = []
    for word in _WORD_RE.findall(text):
        lower = word.lower()
        if lower in stop:
            continue
        tokens.append(lower if any(c.isdigit() for c in lower) else stemmer.stemWord(lower))
        if not word.islower() and not word.isupper() and not word.istitle():
            tokens.extend(p.lower() for p in _CAMEL_RE.findall(word) if len(p) > 1)
    return tokens


class BM25:
    """Okapi BM25 over a small corpus, with the non-negative Lucene idf."""

    def __init__(self, token_lists: list[list[str]], k1: float = 1.4, b: float = 0.75) -> None:
        self.n = len(token_lists)
        lengths = np.array([len(t) for t in token_lists], dtype=np.float32)
        avg = float(lengths.mean()) if self.n else 1.0
        self._norm = k1 * (1.0 - b + b * lengths / max(avg, 1.0))
        self._k1 = k1
        postings: dict[str, tuple[list[int], list[int]]] = defaultdict(lambda: ([], []))
        for i, tokens in enumerate(token_lists):
            for term, tf in Counter(tokens).items():
                ids, tfs = postings[term]
                ids.append(i)
                tfs.append(tf)
        self._postings = {
            term: (np.array(ids, dtype=np.int32), np.array(tfs, dtype=np.float32))
            for term, (ids, tfs) in postings.items()
        }

    def scores(self, query_tokens: Iterable[str]) -> np.ndarray:
        out = np.zeros(self.n, dtype=np.float32)
        for term in set(query_tokens):
            posting = self._postings.get(term)
            if posting is None:
                continue
            ids, tfs = posting
            idf = math.log(1.0 + (self.n - len(ids) + 0.5) / (len(ids) + 0.5))
            out[ids] += idf * tfs * (self._k1 + 1.0) / (tfs + self._norm[ids])
        return out


class DenseEncoder:
    """Sentence-embedding model; imported lazily so lexical-only setups need no torch."""

    def __init__(self, settings: Settings) -> None:
        from sentence_transformers import SentenceTransformer

        self._settings = settings
        self.model = SentenceTransformer(settings.embed_model, device=resolve_device(settings.device))

    def _encode(self, texts: list[str], progress: bool = False) -> np.ndarray:
        vectors = self.model.encode(
            texts,
            batch_size=self._settings.embed_batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=progress,
        )
        return np.asarray(vectors, dtype=np.float32)

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        prefix = self._settings.embed_doc_prefix
        return self._encode([prefix + t for t in texts], progress=True)

    def encode_query(self, query: str) -> np.ndarray:
        return self._encode([self._settings.embed_query_prefix + query])[0]


def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


class Index:
    def __init__(
        self,
        docs: list[dict[str, Any]],
        chunks: list[dict[str, Any]],
        dense: np.ndarray | None,
        manifest: dict[str, Any],
    ) -> None:
        self.docs = {d["id"]: d for d in docs}
        self.chunks = chunks
        self.dense = dense
        self.manifest = manifest

        chunk_docs = [self.docs[c["doc_id"]] for c in chunks]
        self.chunk_language = np.array([d["language"] for d in chunk_docs])
        self.chunk_teacher_only = np.array([bool(d["teacher_exclusive"]) for d in chunk_docs], dtype=bool)
        self.chunks_by_doc: dict[str, list[int]] = defaultdict(list)
        for i, chunk in enumerate(chunks):
            self.chunks_by_doc[chunk["doc_id"]].append(i)

        # One lexical index per language: stemming is language-specific.
        self.bm25: dict[str, tuple[np.ndarray, BM25]] = {}
        for language in sorted(set(self.chunk_language.tolist())):
            ids = np.flatnonzero(self.chunk_language == language)
            self.bm25[language] = (ids, BM25([self._lexical_tokens(int(i), language) for i in ids]))

    def _lexical_tokens(self, chunk_idx: int, language: str) -> list[str]:
        """Chunk tokens, with the document title counted extra: a title match is a strong signal."""
        chunk = self.chunks[chunk_idx]
        title = tokenize(self.docs[chunk["doc_id"]]["title"], language)
        return tokenize(chunk["search_text"], language) + title * TITLE_BOOST

    @property
    def languages(self) -> list[str]:
        return list(self.bm25)

    # ---- persistence

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        with open(directory / "docs.jsonl", "w", encoding="utf-8") as fh:
            for doc in self.docs.values():
                fh.write(json.dumps(doc, ensure_ascii=False) + "\n")
        with open(directory / "chunks.jsonl", "w", encoding="utf-8") as fh:
            for chunk in self.chunks:
                fh.write(json.dumps(chunk, ensure_ascii=False) + "\n")
        if self.dense is not None:
            np.save(directory / "dense.npy", self.dense)
        (directory / "manifest.json").write_text(json.dumps(self.manifest, indent=2), encoding="utf-8")

    @staticmethod
    def load(directory: Path) -> "Index":
        directory = directory.resolve()
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        with open(directory / "docs.jsonl", encoding="utf-8") as fh:
            docs = [json.loads(line) for line in fh]
        with open(directory / "chunks.jsonl", encoding="utf-8") as fh:
            chunks = [json.loads(line) for line in fh]
        dense_file = directory / "dense.npy"
        dense = np.load(dense_file) if dense_file.exists() else None
        if dense is not None and dense.shape[0] != len(chunks):
            raise ValueError(f"dense.npy has {dense.shape[0]} rows but there are {len(chunks)} chunks")
        return Index(docs, chunks, dense, manifest)


def build_index(
    settings: Settings,
    documents: list[Document] | None = None,
    encoder: DenseEncoder | None = None,
) -> Index:
    documents = documents if documents is not None else load_documents(settings)
    chunks: list[dict[str, Any]] = []
    for doc in documents:
        chunks.extend(chunk_document(doc, settings.chunk_max_tokens, settings.chunk_target_tokens))
    LOG.info("%d documents -> %d chunks", len(documents), len(chunks))

    dense = None
    if settings.dense_enabled:
        encoder = encoder or DenseEncoder(settings)
        LOG.info("Embedding %d chunks with %s", len(chunks), settings.embed_model)
        dense = encoder.encode_documents([c["search_text"] for c in chunks])

    manifest = {
        "version": time.strftime("%Y%m%d-%H%M%S"),
        "code_version": __version__,
        "documents": len(documents),
        "chunks": len(chunks),
        "by_kind": dict(Counter(d.kind for d in documents)),
        "by_language": dict(Counter(d.language for d in documents)),
        "embed_model": settings.embed_model if dense is not None else None,
        "embed_doc_prefix": settings.embed_doc_prefix,
        "embed_query_prefix": settings.embed_query_prefix,
    }
    return Index([d.to_dict() for d in documents], chunks, dense, manifest)


def publish_index(index: Index, index_dir: Path, keep: int = 3) -> Path:
    """Write the index to a new version directory and point ``current`` at it atomically."""
    index_dir.mkdir(parents=True, exist_ok=True)
    target = index_dir / index.manifest["version"]
    index.save(target)
    tmp_link = index_dir / f".current.{os.getpid()}"
    if tmp_link.is_symlink() or tmp_link.exists():
        tmp_link.unlink()
    tmp_link.symlink_to(target.name)
    os.replace(tmp_link, index_dir / "current")

    versions = sorted(p for p in index_dir.iterdir() if p.is_dir() and not p.is_symlink() and (p / "manifest.json").exists())
    for old in versions[:-keep]:
        for file in old.iterdir():
            file.unlink()
        old.rmdir()
    return target


def load_current_index(settings: Settings) -> Index:
    current = settings.index_dir / "current"
    if not current.exists():
        raise FileNotFoundError(
            f"No index at {current}. Build one with: dwengo-rag index"
        )
    index = Index.load(current)
    built_with = index.manifest.get("embed_model")
    if index.dense is not None and settings.dense_enabled and built_with != settings.embed_model:
        raise ValueError(
            f"The index was embedded with {built_with!r} but RAG_EMBED_MODEL is {settings.embed_model!r}. "
            "Rebuild it with: dwengo-rag index"
        )
    return index
