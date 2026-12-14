"""Evaluation: retrieval metrics (no LLM needed) and judged answer quality (needs the LLM)."""

from __future__ import annotations

import json
import logging
import random
import re
import statistics
from pathlib import Path
from typing import Any

import yaml

from .chat import ChatService
from .llm import LLMClient, LLMError
from .retrieve import Hit, Retriever

LOG = logging.getLogger(__name__)

_JSON_RE = re.compile(r"\{.*\}", re.S)

JUDGE_SYSTEM = """Je beoordeelt het antwoord van een assistent voor Dwengo-lesmateriaal. Je krijgt de vraag, \
de bronnen die de assistent kreeg, en het antwoord. Beoordeel streng en geef alleen JSON terug met deze velden:
{"grounded": 0-2, "relevant": 0-2, "citations_ok": true|false, "language_ok": true|false, "fluent": 0-2, \
"declined": true|false, "comment": "één zin"}
- grounded: 2 = elke feitelijke bewering staat in de bronnen; 1 = kleine toevoegingen zonder bron; \
0 = verzonnen of foute feiten.
- relevant: 2 = beantwoordt de vraag volledig; 1 = gedeeltelijk; 0 = niet.
- citations_ok: elke verwijzing [n] wijst naar een bron die de bewering echt ondersteunt.
- language_ok: het antwoord is in dezelfde taal als de vraag.
- fluent: 2 = natuurlijk en foutloos taalgebruik; 1 = begrijpelijk maar stroef; 0 = gebrekkig.
- declined: de assistent zegt dat er geen passend materiaal is."""

QUESTION_SYSTEM = """Je schrijft testvragen voor een zoeksysteem over Dwengo-lesmateriaal. Je krijgt één document. \
Schrijf één vraag die een {persona} realistisch zou stellen en die met dit document beantwoord kan worden. \
Gebruik eigen woorden en neem de titel niet letterlijk over. Schrijf in het {language_name}. Geef alleen de vraag."""


def load_golden(path: Path) -> list[dict[str, Any]]:
    items = yaml.safe_load(path.read_text(encoding="utf-8")) or []
    for item in items:
        item["expect"] = [str(e) for e in item.get("expect") or []]
        item.setdefault("role", "student")
        item.setdefault("language", "nl")
    return items


def is_match(hit: Hit, expected: set[str]) -> bool:
    doc = hit.doc
    return doc["hruid"] in expected or any(p["hruid"] in expected for p in doc.get("paths") or [])


def evaluate_retrieval(retriever: Retriever, items: list[dict[str, Any]], k: int) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for item in items:
        result = retriever.search(item["question"], item["language"], item["role"], k=k)
        expected = set(item["expect"])
        rank = next((i for i, hit in enumerate(result.hits, 1) if is_match(hit, expected)), None)
        rows.append(
            {
                "id": item["id"],
                "in_scope": bool(expected),
                "rank": rank,
                "confident": result.confident,
                "best_score": round(result.best_score, 4),
                "top": [f"{h.doc['kind']}:{h.doc['hruid']}" for h in result.hits[:3]],
            }
        )
    in_scope = [r for r in rows if r["in_scope"]]
    out_scope = [r for r in rows if not r["in_scope"]]
    summary = {
        "k": k,
        "in_scope": len(in_scope),
        f"recall@{k}": _mean(r["rank"] is not None for r in in_scope),
        "recall@1": _mean(r["rank"] == 1 for r in in_scope),
        "mrr": _mean(1.0 / r["rank"] if r["rank"] else 0.0 for r in in_scope),
        "in_scope_confident": _mean(r["confident"] for r in in_scope),
        "out_of_scope": len(out_scope),
        "out_of_scope_rejected": _mean(not r["confident"] for r in out_scope),
    }
    return {"summary": summary, "rows": rows}


def _mean(values: Any) -> float | None:
    values = [float(v) for v in values]
    return round(statistics.fmean(values), 3) if values else None


def _parse_json(text: str) -> dict[str, Any] | None:
    match = _JSON_RE.search(text)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except ValueError:
        return None


async def evaluate_answers(service: ChatService, judge: LLMClient, items: list[dict[str, Any]]) -> dict[str, Any]:
    """Generate an answer per item and have the judge model score it."""
    rows: list[dict[str, Any]] = []
    for item in items:
        turn = await service.prepare([{"role": "user", "content": item["question"]}], item["role"], item["language"])
        row: dict[str, Any] = {"id": item["id"], "in_scope": bool(item["expect"]), "question": item["question"]}
        try:
            result = await service.answer(turn)
        except LLMError as exc:
            rows.append({**row, "error": str(exc)})
            continue
        row.update(answer=result["answer"], cited=result["cited"], latency_ms=result["latency_ms"])
        sources = turn.llm_messages[-1]["content"]
        try:
            verdict = _parse_json(
                await judge.complete(
                    [
                        {"role": "system", "content": JUDGE_SYSTEM},
                        {"role": "user", "content": f"{sources}\n\nAntwoord van de assistent:\n{result['answer']}"},
                    ],
                    reasoning_effort="xhigh",
                    max_tokens=8000,
                )
            )
        except LLMError as exc:
            verdict = None
            row["judge_error"] = str(exc)
        row["judge"] = verdict
        rows.append(row)

    judged = [r for r in rows if r.get("judge")]
    in_scope = [r for r in judged if r["in_scope"]]
    out_scope = [r for r in judged if not r["in_scope"]]
    latencies = sorted(r["latency_ms"] for r in rows if "latency_ms" in r)
    summary = {
        "answered": len([r for r in rows if "answer" in r]),
        "judged": len(judged),
        "errors": len([r for r in rows if "error" in r]),
        "grounded_mean_0_2": _mean(r["judge"].get("grounded", 0) for r in judged),
        "fully_grounded": _mean(r["judge"].get("grounded") == 2 for r in judged),
        "relevant_mean_0_2": _mean(r["judge"].get("relevant", 0) for r in in_scope),
        "citations_ok": _mean(bool(r["judge"].get("citations_ok")) for r in in_scope),
        "language_ok": _mean(bool(r["judge"].get("language_ok")) for r in judged),
        "fluent_mean_0_2": _mean(r["judge"].get("fluent", 0) for r in judged),
        "out_of_scope_declined": _mean(bool(r["judge"].get("declined")) for r in out_scope),
        "latency_ms_p50": latencies[len(latencies) // 2] if latencies else None,
        "latency_ms_p95": latencies[min(len(latencies) - 1, int(len(latencies) * 0.95))] if latencies else None,
    }
    return {"summary": summary, "rows": rows}


async def bootstrap_golden(retriever: Retriever, llm: LLMClient, n: int, seed: int = 0) -> list[dict[str, Any]]:
    """Draft golden items: one LLM-written question per sampled document. Review before use."""
    from .prompts import LANGUAGE_NAMES

    rng = random.Random(seed)
    docs = [d for d in retriever.index.docs.values() if len(d["text"]) > 400]
    items: list[dict[str, Any]] = []
    for doc in rng.sample(docs, min(n, len(docs))):
        role = "teacher" if doc["teacher_exclusive"] or doc["kind"] == "path" else rng.choice(["student", "teacher"])
        persona = "leerkracht" if role == "teacher" else "leerling uit het secundair onderwijs"
        try:
            question = await llm.complete(
                [
                    {"role": "system", "content": QUESTION_SYSTEM.format(persona=persona, language_name=LANGUAGE_NAMES.get(doc["language"], "Nederlands"))},
                    {"role": "user", "content": f"Titel: {doc['title']}\n\n{doc['text'][:4000]}"},
                ],
                reasoning_effort="off",
                max_tokens=120,
            )
        except LLMError as exc:
            LOG.warning("Could not write a question for %s: %s", doc["id"], exc)
            continue
        items.append(
            {
                "id": f"auto-{doc['kind']}-{doc['hruid']}-{doc['language']}",
                "role": role,
                "language": doc["language"],
                "question": question.strip().strip('"'),
                "expect": [doc["hruid"]],
            }
        )
    return items
