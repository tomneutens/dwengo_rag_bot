"""One chat turn: work out the search query, retrieve, and stream a grounded answer."""

from __future__ import annotations

import asyncio
import logging
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

from .config import Settings
from .index import STOPWORDS
from .llm import LLMClient, LLMError
from .prompts import REWRITE_SYSTEM, format_source, system_prompt, user_turn
from .retrieve import RetrievalResult, Retriever

LOG = logging.getLogger(__name__)

_CITATION_RE = re.compile(r"\[(\d{1,2})\]")
_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)
_ERROR_TEXT = {
    "nl": "Er ging iets mis bij het opstellen van het antwoord. Probeer het over een ogenblik opnieuw.",
    "en": "Something went wrong while writing the answer. Please try again in a moment.",
    "fr": "Une erreur s'est produite lors de la rédaction de la réponse. Réessayez dans un instant.",
}


def detect_language(text: str) -> str | None:
    """Stop-word vote. Returns None when the text is too short or ambiguous to tell."""
    words = [w.lower() for w in _WORD_RE.findall(text)]
    scores = {lang: sum(w in stop for w in words) for lang, stop in STOPWORDS.items()}
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    if ranked[0][1] == 0 or ranked[0][1] == ranked[1][1]:
        return None
    return ranked[0][0]


@dataclass
class Turn:
    """Everything decided before generation starts."""

    interaction_id: str
    question: str
    query: str
    language: str
    role: str
    retrieval: RetrievalResult
    sources: list[dict[str, Any]]
    llm_messages: list[dict[str, str]]
    started: float = field(default_factory=time.monotonic)


class ChatService:
    def __init__(self, settings: Settings, retriever: Retriever, llm: LLMClient) -> None:
        self.settings = settings
        self.retriever = retriever
        self.llm = llm

    # ---- preparation

    def _language(self, messages: list[dict[str, str]], requested: str | None) -> str:
        if requested:
            return requested
        for message in reversed(messages):  # newest user message that is clear enough
            if message["role"] == "user":
                language = detect_language(message["content"])
                if language:
                    return language
        return self.settings.default_language

    def _history(self, messages: list[dict[str, str]]) -> list[dict[str, str]]:
        limit = self.settings.history_message_chars
        history = [
            {"role": m["role"], "content": m["content"][:limit]}
            for m in messages[:-1][-self.settings.history_messages:]
        ]
        while history and history[0]["role"] != "user":  # a conversation starts with the user
            history.pop(0)
        return history

    async def _search_query(self, question: str, history: list[dict[str, str]]) -> str:
        if not history:
            return question
        transcript = "\n".join(
            f"{'Gebruiker' if m['role'] == 'user' else 'Assistent'}: {m['content'][:600]}" for m in history
        )
        try:
            rewritten = await self.llm.complete(
                [
                    {"role": "system", "content": REWRITE_SYSTEM},
                    {"role": "user", "content": f"Gesprek:\n{transcript}\n\nLaatste vraag: {question}"},
                ],
                reasoning_effort="off",
                max_tokens=self.settings.rewrite_max_tokens,
            )
        except LLMError as exc:
            LOG.warning("Query rewrite failed, searching with the literal question: %s", exc)
            return question
        rewritten = rewritten.strip().strip('"').splitlines()[0].strip() if rewritten.strip() else ""
        return rewritten if 2 < len(rewritten) <= 400 else question

    def _public_source(self, number: int, doc: dict[str, Any], role: str) -> dict[str, Any]:
        url = doc.get("url") or ""
        if role == "teacher" and "learning-path" in url and "te=true" not in url:
            url += "&te=true"  # show teacher-only steps
        path_title = doc["paths"][0]["title"] if doc.get("paths") else ""
        return {
            "n": number,
            "kind": doc["kind"],
            "title": doc["title"],
            "path_title": path_title,
            "language": doc["language"],
            "url": url,
        }

    async def prepare(self, messages: list[dict[str, str]], role: str = "student", language: str | None = None) -> Turn:
        role = "teacher" if role == "teacher" else "student"
        question = messages[-1]["content"].strip()
        history = self._history(messages)
        language = self._language(messages, language)
        query = await self._search_query(question, history)
        retrieval = await asyncio.to_thread(self.retriever.search, query, language, role)

        hits = retrieval.hits if retrieval.confident else []
        sources = [self._public_source(i, hit.doc, role) for i, hit in enumerate(hits, 1)]
        blocks = [format_source(i, hit.doc, hit.text, hit.partial) for i, hit in enumerate(hits, 1)]
        llm_messages = [
            {"role": "system", "content": system_prompt(role, language)},
            *history,
            {"role": "user", "content": user_turn(question, blocks)},
        ]
        return Turn(uuid.uuid4().hex, question, query, language, role, retrieval, sources, llm_messages)

    # ---- generation

    @staticmethod
    def cited_numbers(answer: str, n_sources: int) -> list[int]:
        seen: list[int] = []
        for match in _CITATION_RE.finditer(answer):
            number = int(match.group(1))
            if 1 <= number <= n_sources and number not in seen:
                seen.append(number)
        return seen

    def _summary(self, turn: Turn, answer: str) -> dict[str, Any]:
        return {
            "type": "done",
            "interaction_id": turn.interaction_id,
            "answer": answer,
            "cited": self.cited_numbers(answer, len(turn.sources)),
            "language": turn.language,
            "latency_ms": int((time.monotonic() - turn.started) * 1000),
        }

    async def stream(self, turn: Turn) -> AsyncIterator[dict[str, Any]]:
        """Events: ``sources`` once, ``delta`` per piece of text, then ``done`` or ``error``."""
        yield {"type": "sources", "interaction_id": turn.interaction_id, "sources": turn.sources}
        parts: list[str] = []
        try:
            async for text in self.llm.stream(
                turn.llm_messages,
                reasoning_effort=self.settings.answer_reasoning_effort,
                max_tokens=self.settings.answer_max_tokens,
            ):
                parts.append(text)
                yield {"type": "delta", "text": text}
        except LLMError as exc:
            LOG.error("Generation failed: %s", exc)
            yield {
                "type": "error",
                "interaction_id": turn.interaction_id,
                "message": _ERROR_TEXT.get(turn.language, _ERROR_TEXT["nl"]),
            }
            return
        yield self._summary(turn, "".join(parts).strip())

    async def answer(self, turn: Turn) -> dict[str, Any]:
        """Non-streaming variant; raises LLMError on failure."""
        text = await self.llm.complete(
            turn.llm_messages,
            reasoning_effort=self.settings.answer_reasoning_effort,
            max_tokens=self.settings.answer_max_tokens,
        )
        return {**self._summary(turn, text), "sources": turn.sources}
