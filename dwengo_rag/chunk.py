"""Split documents into retrieval chunks.

Most Dwengo documents are short and become exactly one chunk. Longer ones are split on
headings and paragraphs; a fenced code block is never cut unless it alone exceeds the limit.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from .ingest import Document

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
_FENCE_RE = re.compile(r"^(`{3,}|~{3,})")

_LABELS = {
    "nl": ("Leerpad", "Titel", "Sectie", "Beschrijving", "Trefwoorden", "Notebook"),
    "en": ("Learning path", "Title", "Section", "Description", "Keywords", "Notebook"),
    "fr": ("Parcours", "Titre", "Section", "Description", "Mots-clés", "Notebook"),
}


def approx_tokens(text: str) -> int:
    """Cheap token estimate (about 3.5 characters per token for Dutch prose and code)."""
    return (len(text) * 2 + 6) // 7


@dataclass
class Block:
    text: str
    section: str
    is_heading: bool = False
    is_code: bool = False


def _blocks(text: str) -> list[Block]:
    blocks: list[Block] = []
    section = ""
    buf: list[str] = []
    fence: str | None = None

    def flush(is_code: bool = False) -> None:
        if any(line.strip() for line in buf):
            blocks.append(Block("\n".join(buf).strip("\n"), section, is_code=is_code))
        buf.clear()

    for line in text.split("\n"):
        if fence is not None:
            buf.append(line)
            if line.strip().startswith(fence):
                fence = None
                flush(is_code=True)
            continue
        m = _FENCE_RE.match(line.strip())
        if m:
            flush()
            fence = m.group(1)[0] * 3
            buf.append(line)
            continue
        h = _HEADING_RE.match(line)
        if h:
            flush()
            section = h.group(2).strip("# ").strip()
            blocks.append(Block(line.strip(), section, is_heading=True))
        elif not line.strip():
            flush()
        else:
            buf.append(line)
    flush(is_code=fence is not None)
    return blocks


def _split_oversized(block: Block, max_tokens: int) -> list[Block]:
    """Cut one block that is too large on its own into line-based pieces."""
    max_chars = max_tokens * 7 // 2
    lines = block.text.split("\n")
    head, tail = "", ""
    if block.is_code and len(lines) >= 2:
        head, tail, lines = lines[0], "```", lines[1:-1]

    units: list[str] = []
    for line in lines:
        while len(line) > max_chars:  # a single enormous line: cut at a space where possible
            cut = line.rfind(" ", 0, max_chars)
            cut = cut if cut > max_chars // 2 else max_chars
            units.append(line[:cut])
            line = line[cut:].lstrip()
        units.append(line)

    pieces: list[Block] = []
    cur: list[str] = []
    size = 0
    for unit in units:
        if cur and size + len(unit) + 1 > max_chars:
            body = "\n".join(cur)
            pieces.append(Block(f"{head}\n{body}\n{tail}" if block.is_code else body, block.section, is_code=block.is_code))
            cur, size = [], 0
        cur.append(unit)
        size += len(unit) + 1
    if cur:
        body = "\n".join(cur)
        pieces.append(Block(f"{head}\n{body}\n{tail}" if block.is_code else body, block.section, is_code=block.is_code))
    return pieces


def _main_section(blocks: list[Block]) -> str:
    """The section that most of the chunk's text belongs to."""
    sizes: dict[str, int] = {}
    for block in blocks:
        sizes[block.section] = sizes.get(block.section, 0) + len(block.text)
    return max(sizes, key=lambda name: sizes[name]) if sizes else ""


def split_text(text: str, max_tokens: int, target_tokens: int) -> list[tuple[str, str]]:
    """Return ``[(section, chunk_text), ...]``."""
    if approx_tokens(text) <= max_tokens:
        return [("", text)]

    blocks: list[Block] = []
    for block in _blocks(text):
        blocks.extend(_split_oversized(block, max_tokens) if approx_tokens(block.text) > max_tokens else [block])

    chunks: list[tuple[str, str]] = []
    cur: list[Block] = []
    size = 0

    def emit() -> None:
        nonlocal cur, size
        # A heading left dangling at the end belongs to the next chunk.
        carry: list[Block] = []
        while cur and cur[-1].is_heading:
            carry.insert(0, cur.pop())
        if cur:
            chunks.append((_main_section(cur), "\n\n".join(b.text for b in cur)))
        cur = carry
        size = sum(approx_tokens(b.text) for b in cur)

    for block in blocks:
        tokens = approx_tokens(block.text)
        if cur and (size + tokens > max_tokens or (block.is_heading and size >= target_tokens)):
            emit()
        cur.append(block)
        size += tokens
    if cur:
        # Do not drop trailing headings of the very last chunk.
        section = _main_section(cur)
        if any(not b.is_heading for b in cur):
            chunks.append((section, "\n\n".join(b.text for b in cur)))
        elif chunks:
            last_section, last_text = chunks[-1]
            chunks[-1] = (last_section, last_text + "\n\n" + "\n\n".join(b.text for b in cur))
    return _merge_small(chunks)


def _merge_small(chunks: list[tuple[str, str]], min_tokens: int = 60) -> list[tuple[str, str]]:
    """Fold fragments too small to stand alone ("Bron: <link>") into a neighbour."""
    merged: list[tuple[str, str]] = []
    for section, text in chunks:
        if merged and (approx_tokens(text) < min_tokens or approx_tokens(merged[-1][1]) < min_tokens):
            prev_section, prev_text = merged[-1]
            merged[-1] = (prev_section or section, prev_text + "\n\n" + text)
        else:
            merged.append((section, text))
    return merged


def context_header(doc: Document, section: str = "") -> str:
    """Lines that situate a chunk: path, title, section, description, keywords.

    Prepended to the text that is embedded and lexically indexed, so a chunk that only says
    "Je kan deze functie dan oproepen ..." is still findable by its topic.
    """
    path_l, title_l, section_l, desc_l, kw_l, nb_l = _LABELS.get(doc.language, _LABELS["nl"])
    lines: list[str] = []
    if doc.kind == "path":
        lines.append(f"{path_l}: {doc.title}")
    else:
        if doc.paths:
            lines.append(f"{path_l}: " + "; ".join(p["title"] for p in doc.paths[:3]))
        lines.append(f"{nb_l if doc.kind == 'notebook' else title_l}: {doc.title}")
    if section and section.lower() != doc.title.lower():
        lines.append(f"{section_l}: {section}")
    if doc.description and doc.kind != "path":
        lines.append(f"{desc_l}: {doc.description}")
    if doc.keywords:
        lines.append(f"{kw_l}: " + ", ".join(doc.keywords[:15]))
    return "\n".join(lines)


def chunk_document(doc: Document, max_tokens: int, target_tokens: int) -> list[dict[str, Any]]:
    chunks = []
    for i, (section, text) in enumerate(split_text(doc.text, max_tokens, target_tokens)):
        chunks.append(
            {
                "chunk_id": f"{doc.id}#{i}",
                "doc_id": doc.id,
                "ordinal": i,
                "section": section,
                "text": text,
                "search_text": f"{context_header(doc, section)}\n\n{text}",
            }
        )
    return chunks
