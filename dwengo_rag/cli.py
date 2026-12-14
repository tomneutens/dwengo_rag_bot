"""Command line: ``dwengo-rag index | search | chat | eval | draft-golden``."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import time
from pathlib import Path

import yaml

from .config import Settings, get_settings


def _retriever(settings: Settings, mode: str = "full"):
    """mode: full | lexical | dense-free variants for comparing pipeline stages."""
    from .index import DenseEncoder, load_current_index
    from .retrieve import Reranker, Retriever

    index = load_current_index(settings)
    use_dense = settings.dense_enabled and index.dense is not None and mode != "lexical"
    use_rerank = settings.rerank_enabled and mode not in ("lexical", "hybrid")
    encoder = DenseEncoder(settings) if use_dense else None
    if encoder is None:
        index.dense = None
    return Retriever(index, settings, encoder, Reranker(settings) if use_rerank else None)


def cmd_index(args: argparse.Namespace, settings: Settings) -> int:
    from .index import build_index, publish_index

    settings = settings.model_copy(
        update={"sync_repos": args.sync or settings.sync_repos, "dense_enabled": settings.dense_enabled and not args.no_dense}
    )
    started = time.monotonic()
    index = build_index(settings)
    target = publish_index(index, settings.index_dir)
    print(json.dumps(index.manifest, indent=2))
    print(f"Published to {target} in {time.monotonic() - started:.0f}s")
    return 0


def cmd_search(args: argparse.Namespace, settings: Settings) -> int:
    result = _retriever(settings, args.mode).search(args.query, args.language, args.role, k=args.k)
    print(f"confident={result.confident} best_score={result.best_score:.4f} languages={result.languages}")
    for i, hit in enumerate(result.hits, 1):
        doc = hit.doc
        path = doc["paths"][0]["title"] if doc["paths"] else ""
        print(f"{i}. {hit.score:.4f} [{doc['kind']}/{doc['language']}] {doc['title']}" + (f"  (leerpad: {path})" if path else ""))
        print(f"   {doc['url']}")
        if args.show:
            print("   " + hit.text[:600].replace("\n", "\n   ") + "\n")
    return 0


def cmd_chat(args: argparse.Namespace, settings: Settings) -> int:
    from .chat import ChatService
    from .llm import LLMClient

    async def loop() -> None:
        llm = LLMClient(settings)
        service = ChatService(settings, _retriever(settings), llm)
        messages: list[dict[str, str]] = []
        print(f"Dwengo chat ({args.role}). Lege regel of Ctrl-D om te stoppen.")
        try:
            while True:
                try:
                    question = input("\n> ").strip()
                except EOFError:
                    break
                if not question:
                    break
                messages.append({"role": "user", "content": question})
                turn = await service.prepare(messages, args.role, args.language)
                answer = ""
                async for event in service.stream(turn):
                    if event["type"] == "delta":
                        print(event["text"], end="", flush=True)
                        answer += event["text"]
                    elif event["type"] == "done":
                        print()
                        for source in turn.sources:
                            if source["n"] in event["cited"]:
                                print(f"  [{source['n']}] {source['title']}  {source['url']}")
                    elif event["type"] == "error":
                        print(f"\n! {event['message']}")
                messages.append({"role": "assistant", "content": answer})
        finally:
            await llm.aclose()

    asyncio.run(loop())
    return 0


def cmd_eval(args: argparse.Namespace, settings: Settings) -> int:
    from .evaluate import evaluate_answers, evaluate_retrieval, load_golden

    items = load_golden(Path(args.golden))
    retriever = _retriever(settings, args.mode)
    report = {"mode": args.mode, "index": retriever.index.manifest, "retrieval": evaluate_retrieval(retriever, items, args.k)}
    print(json.dumps(report["retrieval"]["summary"], indent=2))
    for row in report["retrieval"]["rows"]:
        missed = row["in_scope"] and row["rank"] is None
        leaked = not row["in_scope"] and row["confident"]
        if missed or leaked:
            print(f"  {'MISS' if missed else 'NOT REJECTED'} {row['id']}: top={row['top']} score={row['best_score']}")

    if not args.retrieval_only:
        from .chat import ChatService
        from .llm import LLMClient

        async def run() -> dict:
            llm = LLMClient(settings)
            try:
                return await evaluate_answers(ChatService(settings, retriever, llm), llm, items)
            finally:
                await llm.aclose()

        report["answers"] = asyncio.run(run())
        print(json.dumps(report["answers"]["summary"], indent=2))

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Report written to {out}")
    return 0


def cmd_draft_golden(args: argparse.Namespace, settings: Settings) -> int:
    from .evaluate import bootstrap_golden
    from .llm import LLMClient

    async def run() -> list[dict]:
        llm = LLMClient(settings)
        try:
            return await bootstrap_golden(_retriever(settings, "lexical"), llm, args.n, args.seed)
        finally:
            await llm.aclose()

    items = asyncio.run(run())
    Path(args.out).write_text(yaml.safe_dump(items, allow_unicode=True, sort_keys=False, width=200), encoding="utf-8")
    print(f"{len(items)} draft items written to {args.out}. Review them before adding to the golden set.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="dwengo-rag", description=__doc__)
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("index", help="build and publish the search index")
    p.add_argument("--sync", action="store_true", help="clone/update the content repositories first")
    p.add_argument("--no-dense", action="store_true", help="lexical index only (no embedding model needed)")
    p.set_defaults(func=cmd_index)

    modes = ["full", "hybrid", "lexical"]
    p = sub.add_parser("search", help="show what retrieval returns for a question")
    p.add_argument("query")
    p.add_argument("--role", choices=["student", "teacher"], default="student")
    p.add_argument("--language", default=None)
    p.add_argument("-k", type=int, default=None)
    p.add_argument("--mode", choices=modes, default="full", help="full = hybrid + reranker")
    p.add_argument("--show", action="store_true", help="print the retrieved text")
    p.set_defaults(func=cmd_search)

    p = sub.add_parser("chat", help="chat in the terminal (needs the LLM server)")
    p.add_argument("--role", choices=["student", "teacher"], default="student")
    p.add_argument("--language", default=None)
    p.set_defaults(func=cmd_chat)

    p = sub.add_parser("eval", help="run the evaluation set")
    p.add_argument("--golden", default="eval/golden.yaml")
    p.add_argument("-k", type=int, default=6)
    p.add_argument("--mode", choices=modes, default="full")
    p.add_argument("--retrieval-only", action="store_true", help="skip answer generation and judging")
    p.add_argument("--out", default=None, help="write the full report as JSON")
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("draft-golden", help="let the LLM draft evaluation questions for review")
    p.add_argument("-n", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="eval/golden.draft.yaml")
    p.set_defaults(func=cmd_draft_golden)

    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    return args.func(args, get_settings())


if __name__ == "__main__":
    sys.exit(main())
