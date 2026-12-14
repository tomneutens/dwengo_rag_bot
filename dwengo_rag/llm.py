"""Async client for an OpenAI-compatible chat endpoint (llama-server in production).

The server applies the model's own chat template, so we only ever send role/content messages.
Qwen4 reasoning is controlled per request with ``reasoning_effort``; the sampling settings
below are the ones its model card recommends for each mode.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, AsyncIterator

import httpx

from .config import Settings

LOG = logging.getLogger(__name__)

_THINKING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0}
_NON_THINKING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", re.S)


class LLMError(RuntimeError):
    pass


class LLMClient:
    def __init__(self, settings: Settings, transport: httpx.AsyncBaseTransport | None = None) -> None:
        headers = {"Authorization": f"Bearer {settings.llm_api_key}"} if settings.llm_api_key else {}
        self._model = settings.llm_model
        self._http = httpx.AsyncClient(
            base_url=settings.llm_base_url.rstrip("/"),
            headers=headers,
            timeout=httpx.Timeout(settings.llm_timeout_s, connect=10.0),
            transport=transport,
        )

    async def aclose(self) -> None:
        await self._http.aclose()

    def _payload(self, messages: list[dict[str, str]], reasoning_effort: str, max_tokens: int, **extra: Any) -> dict[str, Any]:
        sampling = _NON_THINKING if reasoning_effort == "off" else _THINKING
        return {
            "model": self._model,
            "messages": messages,
            "max_tokens": max_tokens,
            "reasoning_effort": reasoning_effort,
            **sampling,
            **extra,
        }

    async def complete(self, messages: list[dict[str, str]], reasoning_effort: str = "off", max_tokens: int = 256, **extra: Any) -> str:
        try:
            resp = await self._http.post(
                "/chat/completions", json=self._payload(messages, reasoning_effort, max_tokens, **extra)
            )
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"].get("content") or ""
        except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
            raise LLMError(f"LLM request failed: {exc}") from exc
        return _THINK_BLOCK_RE.sub("", content).strip()

    async def stream(self, messages: list[dict[str, str]], reasoning_effort: str = "low", max_tokens: int = 1024, **extra: Any) -> AsyncIterator[str]:
        """Yield answer text as it is generated. Reasoning tokens are never yielded."""
        payload = self._payload(messages, reasoning_effort, max_tokens, stream=True, **extra)
        strip = _ThinkStripper()
        try:
            async with self._http.stream("POST", "/chat/completions", json=payload) as resp:
                if resp.status_code >= 400:
                    body = (await resp.aread()).decode("utf-8", "replace")[:300]
                    raise LLMError(f"LLM returned HTTP {resp.status_code}: {body}")
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        choices = json.loads(data).get("choices") or []
                    except ValueError:
                        continue
                    if not choices:
                        continue
                    text = strip.feed((choices[0].get("delta") or {}).get("content") or "")
                    if text:
                        yield text
        except httpx.HTTPError as exc:
            raise LLMError(f"LLM stream failed: {exc}") from exc
        tail = strip.flush()
        if tail:
            yield tail


class _ThinkStripper:
    """Remove ``<think>…</think>`` from a stream, in case the server leaves reasoning inline
    instead of sending it as separate ``reasoning_content``."""

    _OPEN, _CLOSE = "<think>", "</think>"

    def __init__(self) -> None:
        self._buf = ""
        self._inside = False

    def feed(self, text: str) -> str:
        self._buf += text
        out: list[str] = []
        while self._buf:
            if self._inside:
                end = self._buf.find(self._CLOSE)
                if end < 0:
                    self._buf = self._buf[-(len(self._CLOSE) - 1):]  # keep a possible split tag
                    break
                self._buf = self._buf[end + len(self._CLOSE):].lstrip("\n")
                self._inside = False
                continue
            start = self._buf.find(self._OPEN)
            if start >= 0:
                out.append(self._buf[:start])
                self._buf = self._buf[start + len(self._OPEN):]
                self._inside = True
                continue
            # Hold back a tail that could be the beginning of "<think>".
            keep = next((n for n in range(len(self._OPEN) - 1, 0, -1) if self._buf.endswith(self._OPEN[:n])), 0)
            out.append(self._buf[: len(self._buf) - keep])
            self._buf = self._buf[len(self._buf) - keep:]
            break
        return "".join(out)

    def flush(self) -> str:
        rest, self._buf = ("" if self._inside else self._buf), ""
        return rest
